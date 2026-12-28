#!/usr/bin/env bash
# 2026-12-21 queue for section 10 of notes/t5-large-results-report.md + extra seeds + MOSE on upstream DOME.
# t5-large only. Every retrieval score at 100 beams (per-round scores too: --eval_beams 100).
# Jobs come from queues/t5large_todo_jobs.txt, re-read before every job (edit it to reorder/remove pending jobs).
# A job is done when its name is in runs/t5large_todo_queue.done. Log: runs/t5large_todo_queue.log
set -u
W=$(cd "$(dirname "$0")/.." && pwd); cd "$W"
M=/home/ubuntu/projects/GR/model_editing
export DOME_DIR=/home/ubuntu/projects/GR/DOME PYTHONUNBUFFERED=1
PY=$M/.venv/bin/python; L=$M/data/output/t5-large-release; D=$M/data/nq320k_release; C=$M/runs/dome_upstream_t5large_common
Q=$M/runs/t5large_todo_queue.log; DONE=$M/runs/t5large_todo_queue.done; JOBS=$W/queues/t5large_todo_jobs.txt
exec 9>$M/runs/t5large_todo_queue.lock; echo "waiting for queue lock $(date -Iseconds)" >> $M/runs/t5large_todo_queue.log; flock 9  # waits for an older queue to finish
touch $DONE

seq_run() {  # name, extra args...
  rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  $PY dome_sequential.py --run_dir "$M/runs/$1" --model_path $L --data_dir $D --hparams $C/hp_L14-18.json \
      --cache_dir $C/stats --sample_from dev2 --rounds 10 --docs_per_round 100 "${@:2}" > "$M/runs/$1/logs/main.log" 2>&1; }
rescore() {  # name, src run
  rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  $PY eval_saved_rounds.py --src_run "$M/runs/$2" --run_dir "$M/runs/$1" --rounds 1 2 3 4 5 6 7 8 9 \
      > "$M/runs/$1/logs/main.log" 2>&1; }
rescore_at() {  # name, src run, rounds...: full 100-beam scores of saved rounds of a run stopped early (no model_final)
  rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  $PY eval_saved_rounds.py --src_run "$M/runs/$2" --run_dir "$M/runs/$1" --skip_final_check --rounds "${@:3}" \
      > "$M/runs/$1/logs/main.log" 2>&1; }
golden() {  # name: all 20 five-layer blocks, 100 proxy docs, old docs at 100 beams
  rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  $PY golden_blocks.py --run_dir "$M/runs/$1" --model_path $L --data_dir $D --hparams $C/hp_L14-18.json \
      --cache_dir $C/stats --old_beams 100 > "$M/runs/$1/logs/main.log" 2>&1; }
oneshot_new() {  # name, config: one update of 1,000 dev2 docs (seed-0 pool positions 0-999, the sequential runs' docs)
  # with DOME e8e8481 (update_scale, wider layer range) through dome_sequential.py; fresh covariance cache so the
  # one-time covariance cost is timed; 100 beams; full dev1 + all dev2 queries of the edited docs.
  local ND=$M/runs/dome_code_e8e8481; rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  DOME_DIR=$ND DOME_SHA=e8e8481 $PY dome_sequential.py --run_dir "$M/runs/$1" --model_path $L --data_dir $D \
      --hparams $ND/configs/$2 --cache_dir "$M/runs/$1/stats" --sample_from dev2 --rounds 1 --docs_per_round 1000 \
      --eval_beams 100 --log_update > "$M/runs/$1/logs/main.log" 2>&1; }
mose_new() {  # name, docs, post: MOSE one-shot with DOME e8e8481's configs/dome_1000.json (layers 0-18, update_scale 1.75,
  # lambda 7000); covariance reused from the DOME cfg1000 run (same model, pairs, layers; its 13 min is reported there)
  local ND=$M/runs/dome_code_e8e8481; rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  DOME_DIR=$ND DOME_SHA=e8e8481 $PY dome_sequential.py --run_dir "$M/runs/$1" --model_path $L --data_dir $D \
      --hparams $ND/configs/dome_1000.json --cache_dir $M/runs/dome_e8e8481_t5large_1000docs_cfg1000/stats \
      --sample_from dev2 --rounds 1 --docs_per_round $2 --eval_beams 100 --update mose --mose_post $3 \
      > "$M/runs/$1/logs/main.log" 2>&1; }
seq_new() {  # name, hparams json, extra args: 10 x 100 sequential with DOME e8e8481, covariance refreshed, 100 beams
  local ND=$M/runs/dome_code_e8e8481; rm -rf "$M/runs/$1"; mkdir -p "$M/runs/$1/logs"
  DOME_DIR=$ND DOME_SHA=e8e8481 $PY dome_sequential.py --run_dir "$M/runs/$1" --model_path $L --data_dir $D \
      --hparams "$2" --cache_dir $M/runs/dome_e8e8481_t5large_1000docs_cfg1000/stats --sample_from dev2 \
      --rounds 10 --docs_per_round 100 --refresh_cov --eval_beams 100 --save_round_weights "${@:3}" \
      > "$M/runs/$1/logs/main.log" 2>&1; }
oneshot() {  # name, seed: upstream run_dome.py + evaluate.py (100 beams) + edit vector sizes, layers 14-18, 1,000 docs
  local R=$M/runs/$1 E=$M/runs/$1/edit_L14-18; rm -rf "$R"; mkdir -p "$R/logs"
  ( cd $DOME_DIR && echo "DOME git: $(git rev-parse HEAD) seed=$2" &&
    $PY scripts/run_dome.py --data_dir $D --model_path $L --output_dir $E --num_docs 1000 --sample_from dev2 \
        --hparams $C/hp_L14-18.json --cache_dir $C/stats --seed $2 &&
    $PY scripts/evaluate.py --data_dir $D --model_path $E --splits dev1.json $E/dev2_edited.json --num_beams 100 \
        --output $E/eval.json ) > "$R/logs/main.log" 2>&1 &&
  $PY edit_vector_stats.py $E > "$R/logs/edit_vector_stats.log" 2>&1; }

export CODE_SHA=$(cat "$W/CODE_SHA")
echo "QUEUE START $(date -Iseconds) code $CODE_SHA in $W DOME $(git -C $DOME_DIR rev-parse --short HEAD)" >> $Q
while :; do
  job=$(grep -v '^\s*#' $JOBS | grep -v '^\s*$' | while read -r n rest; do grep -qx "$n" $DONE || { echo "$n $rest"; break; }; done)
  [ -n "$job" ] || break
  set -- $job; name=$1; fn=$2; shift 2
  echo "START $name $(date -Iseconds) :: $fn $*" >> $Q
  $fn "$name" "$@"; rc=$?
  echo "END $name $(date -Iseconds) rc=$rc" >> $Q
  echo "$name" >> $DONE   # failed jobs are marked done too (rc in the log), so the queue moves on
done
echo "QUEUE DONE $(date -Iseconds)" >> $Q
