Predicting Final Grades in Mathematics and Portuguese
Extract this archive and run the commands below from its root. Student_Grades_Data.zip contains the two course files and their original attribution.
In a virtual environment with the accompanying requirements.txt installed run:
  python experiment.py Student_Grades_Data.zip reproduced
  python exact.py Student_Grades_Data.zip reproduced
  python summarize.py reproduced
  python figures.py Student_Grades_Data.zip reproduced
analysis_ga.py supplies the shared ridge and genetic-search routines imported by experiment.py. Its standalone entry point reproduces the earlier two-stage study using the original nested archive. The four commands above reproduce the current manuscript.
Outputs under out/ are the reference results. Compare numeric outputs within 1e-8 across platforms.
predictions.csv: course, stage, design, seed, fold, zero-based source row, test school, observed G3, method, predicted G3.
masks.csv: training-specific field count and pipe-delimited selected source columns.
exact.csv: exact inner objective and test error for four subset penalties. The gap column compares the original GA mask with the exact mask at a given cost; the GA was optimized at 0.02.
performance.csv: pooled record-level metrics within each design, seed, subject, stage, and method. For school-specific results, filter predictions.csv by test school first.
For Figures 1–2, raw records are read directly; Figures 3–7 use saved held-out results. Figures 2, 5 and 6 are exported at 900 dpi, the others at 600 dpi.

Revision timing benchmark
Environment for the reported timing: Intel Xeon Platinum 8573C, Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0.
Linux command (from the extracted archive root):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark.py Student_Grades_Data.zip out
The output reports course, stage, zero-based fold, GA seconds and exhaustive-search seconds. Course and stage may contain spaces. Reference wall times from the revision run appear in timings.csv. The benchmark writes out/timed_exact.csv and checks the original masks against the saved primary masks. Wall times depend on hardware and software.
