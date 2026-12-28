#!/bin/bash
R=/home/ubuntu/projects/GR/model_editing/runs/dome_e8e8481_seq_t5large_cfg_blocks_B_to10000; Q=/home/ubuntu/projects/GR/model_editing/runs/t5large_todo_queue.log
until grep -qa "ROUND 50/100" $R/logs/main.log && [ -f $R/round_weights/round050.pt ]; do sleep 20; done
sleep 5
kill 205039                                   # queue g (bash), so it starts no further job
PID=$(pgrep -f "dome_sequential.py --run_dir $R ")
kill $PID; while kill -0 $PID 2>/dev/null; do sleep 2; done
echo "END dome_e8e8481_seq_t5large_cfg_blocks_B_to10000 $(date -Iseconds) rc=stopped-by-request-after-round-50 (round050.pt saved)" >> $Q
echo dome_e8e8481_seq_t5large_cfg_blocks_B_to10000 >> /home/ubuntu/projects/GR/model_editing/runs/t5large_todo_queue.done
cd /home/ubuntu/projects/GR/model_editing/runs/code_todo_2026-12-28h && setsid nohup bash queues/t5large_todo_queue.sh > /home/ubuntu/projects/GR/model_editing/runs/t5large_todo_queue_h.out 2>&1 < /dev/null &
echo "stopped run pid $PID, queue h started $(date -Iseconds)"
