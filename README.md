# Clustering and document representations

`kmeans.py` implements K-Means with squared-distance seeding, Lloyd updates, multiple restarts, and the `fit(X)` and `predict(X)` methods. `run_experiments.py` compares it with scikit-learn K-Means and GaussianMixture. The animal experiment sweeps 2–8 clusters. The text experiment cleans the full Twenty Newsgroups archive and compares count and TF-IDF features at 20 clusters by default.

From this directory, install and run:

```sh
python3 -m pip install -r requirements.txt
python3 run_experiments.py
python3 build_report.py
```

The full archive is read from `../twenty+newsgroups/20_newsgroups.tar.gz`. To use another path or a different text cluster count, run `python3 run_experiments.py --newsgroups /path/to/20_newsgroups.tar.gz --text-clusters 15 --output-dir results_k15`. Run `python3 run_experiments.py --help` for all options. The supplied report describes the default experiment.

`results/` contains the animal silhouette, inertia, and BIC scores, animal cluster sizes and means, text agreement metrics, and the two clustering figures. It also contains `results.json` with all reported settings and metrics. `build_report.py` reads the default results and creates `report.pdf`.

To reproduce the report typography, install Times New Roman before running the scripts. If the PDF builder cannot locate the font, set `TNR_FONT_DIR` to the directory containing its TrueType files.

In the default run, both K-Means implementations selected two animal clusters by silhouette, and the Gaussian mixture selected five by BIC. Across 19,997 posts, TF-IDF improved agreement over raw counts for all three models. The TF-IDF Gaussian mixture achieved the highest NMI, 0.303.
