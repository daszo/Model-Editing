"""The editing pipeline shared by DOME and MOSE.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from typing import Callable, Dict, List, Tuple, Optional, Any
import time

from util.cli import handle_cache_management, initialize_hyperparameters, initialize_model, initialize_multiprocessing, parse_arguments
from util.data import load_edit_requests, prepare_test_requests
from util.hparams import T5DocIDEditHyperParams
from util.model import ModelAndTokenizer
from util.persistence import save_edited_model



# ============================================================
# SHARED PIPELINE
# ============================================================

def run(
        editor_cls: type,
        apply_edit: Callable[[Any, ModelAndTokenizer, List[Dict], Any], ModelAndTokenizer],
        banner: str,
        done_banner: str,
) -> None:
    """The editing pipeline both DOME and MOSE run.

    Every step here is identical for the two methods: parse args, init
    multiprocessing, handle cache, load the model and hyperparameters, load and
    interleave the edit requests, then save and report. Only stage 7 differs,
    which is why it arrives as `apply_edit` rather than being written twice.

    Args:
        editor_cls: Editor class to instantiate with the hyperparameters.
        apply_edit: Stage 7. Receives (editor, mt, test_requests, args) and
            returns the edited ModelAndTokenizer.
        banner: Title printed at start.
        done_banner: Title printed on completion.
    """
    start_time: float = time.time()

    print(f"\n{'#' * 70}")
    print(f"#{banner.center(68)}#")
    print(f"#{'=' * 68}#")
    print(f"{'#' * 70}\n")

    args: Any = parse_arguments()
    initialize_multiprocessing()

    if args.clear_cache or args.list_cache:
        handle_cache_management(args)
        return

    mt: ModelAndTokenizer = initialize_model(args)
    hparams: T5DocIDEditHyperParams = initialize_hyperparameters(args)

    print(f"{'=' * 70}")
    print(f"Loading Data Files")
    print(f"{'=' * 70}\n")

    edit_requests: List[Dict] = load_edit_requests(args.fact_file)
    doc_edit_requests: List[Dict] = load_edit_requests(args.doc_file)

    print(f"Data loading summary:")
    print(f"  - Pseudo examples: {len(edit_requests)}")
    print(f"  - Document examples: {len(doc_edit_requests)}")
    print(f"{'=' * 70}\n")

    test_requests: List[Dict] = prepare_test_requests(
        edit_requests=edit_requests,
        doc_edit_requests=doc_edit_requests,
        num_cases=args.num_cases,
        pseudo_num=args.pseudo_num
    )

    print(f"\n{'=' * 70}")
    print(f"{banner}")
    print(f"{'=' * 70}\n")

    editor: Any = editor_cls(hparams)
    edited_model: ModelAndTokenizer = apply_edit(editor, mt, test_requests, args)

    elapsed_time: float = time.time() - start_time

    save_edited_model(
        edited_model=edited_model,
        hparams=hparams,
        args=args,
        elapsed_time=elapsed_time
    )

    print(f"\n{'#' * 70}")
    print(f"#{done_banner.center(68)}#")
    print(f"#{'=' * 68}#")
    print(f"#  Total time: {elapsed_time:.2f}s{' ' * (55 - len(f'{elapsed_time:.2f}s'))}#")
    print(f"#  Cases processed: {args.num_cases}{' ' * (51 - len(str(args.num_cases)))}#")
    print(f"#  Layers edited: {len(args.layers)}{' ' * (53 - len(str(len(args.layers))))}#")
    print(f"{'#' * 70}\n")
