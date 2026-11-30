"""
__main__.py - Entry point for running privacy module directly as `python -m privacy`.
"""

import sys
from privacy.crypto_engine import main

if __name__ == "__main__":
    sys.exit(main())
