"""Loading and interleaving edit requests.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from dsets import KnownsDataset
from typing import Callable, Dict, List, Tuple, Optional, Any
import os
import re




# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================

def load_edit_requests(file_path: str) -> List[Dict]:
    """
    Load edit requests from JSON file in knowns format.

    Expected format:
    {
        "prompt": "query text",
        "attribute": "$0$ $5$ $12$",
        "known_id": 1
    }

    Args:
        file_path: Path to JSON file

    Returns:
        List of edit request dictionaries with keys:
        - query: Query text
        - target_docids: List of DocID strings
        - case_id: Unique identifier
    """
    print(f"\n{'=' * 70}")
    print(f"Loading Edit Requests")
    print(f"{'=' * 70}")
    print(f"Source file: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Load knowns dataset
    knowns = KnownsDataset(file_path)
    edit_requests = []

    # Regular expression to extract DocIDs in format "$N$"
    docid_pattern = r'\$(\d+)\$'

    # Convert knowns format to edit request format
    for item in knowns:
        query = item.get("prompt", "").strip()
        attribute = item.get("attribute", "").strip()

        if not query or not attribute:
            continue

        # Extract DocID sequence from attribute string
        docids = re.findall(docid_pattern, attribute)

        if docids:
            edit_requests.append({
                "query": query,
                "target_docids": docids,
                "case_id": str(item.get("known_id", len(edit_requests)))
            })

    print(f"✓ Loaded {len(edit_requests)} edit requests")
    print(f"{'=' * 70}\n")

    return edit_requests



def prepare_test_requests(
        edit_requests: List[Dict],
        doc_edit_requests: List[Dict],
        num_cases: int,
        pseudo_num: int
) -> List[Dict]:
    """
    Prepare test requests by interleaving document and pseudo requests.

    Structure:
    - For each document (num_cases total):
        1. Add document request
        2. Add pseudo_num pseudo examples

    This creates a pattern: [doc1, pseudo1_1, ..., pseudo1_10, doc2, pseudo2_1, ...]

    Args:
        edit_requests: List of pseudo edit requests
        doc_edit_requests: List of document edit requests
        num_cases: Number of documents to process
        pseudo_num: Number of pseudo examples per document

    Returns:
        Combined list of test requests
    """
    print(f"\n{'=' * 70}")
    print(f"Preparing Test Requests")
    print(f"{'=' * 70}")
    print(f"Documents: {num_cases}")
    print(f"Pseudo examples per document: {pseudo_num}")

    test_requests = []

    # Calculate total pseudo requests needed
    total_pseudo_needed = num_cases * pseudo_num
    pseudo_subset = edit_requests[:total_pseudo_needed]

    # Interleave document and pseudo requests
    for i in range(0, len(pseudo_subset), pseudo_num):
        doc_index = i // pseudo_num

        # Add document request if available
        if doc_index < len(doc_edit_requests):
            test_requests.append(doc_edit_requests[doc_index])

        # Add pseudo examples for this document
        pseudo_batch = pseudo_subset[i:i + pseudo_num]
        test_requests.extend(pseudo_batch)

    print(f"✓ Prepared {len(test_requests)} total test requests")
    print(f"  - Document requests: {min(num_cases, len(doc_edit_requests))}")
    print(f"  - Pseudo requests: {len(pseudo_subset)}")
    print(f"{'=' * 70}\n")

    return test_requests
