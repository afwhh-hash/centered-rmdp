"""Refinement at smaller primal scales following instability on the largest development models."""
from refine import *
if __name__=='__main__':
    FINAL['OE'] += [(.009,.026),(.01,.03),(.011,.028),(.012,.026),(.012,.029)]
    main()
