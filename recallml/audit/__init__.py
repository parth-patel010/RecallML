"""Deletion audits: compare an updated model or store with one that never held the data, attack it,
and issue a signed certificate that says what was tested and what was not.

Nothing here proves that data was forgotten. The strongest verdict is `no_detectable_leakage`,
and it is only issued when the same test demonstrably detects the data before the deletion."""
