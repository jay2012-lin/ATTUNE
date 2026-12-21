import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prism8_test_table as P

root = os.environ.get('VERITAS_ROOT', 'runs/veritas/test/s8_lib1f')
P.ROWS = [(f'VERITAS ({os.path.basename(root)})', root)] + [r for r in P.ROWS if not r[0].startswith(('PRISM', '  -'))]
P.main()
