"""Build the default experiment's three-page PDF from the saved results."""

import json
import os
from functools import partial
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PAGE_WIDTH = 7.0 * inch
FONT = "TimesNewRoman"


def register_fonts():
    directories = [
        Path(os.environ.get("TNR_FONT_DIR", "/System/Library/Fonts/Supplemental")),
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
        Path("/usr/share/fonts/truetype/msttcorefonts"),
    ]
    faces = (
        ("", "Times New Roman.ttf", "times.ttf", "Times_New_Roman.ttf"),
        ("-Bold", "Times New Roman Bold.ttf", "timesbd.ttf", "Times_New_Roman_Bold.ttf"),
        ("-Italic", "Times New Roman Italic.ttf", "timesi.ttf", "Times_New_Roman_Italic.ttf"),
        ("-BoldItalic", "Times New Roman Bold Italic.ttf", "timesbi.ttf", "Times_New_Roman_Bold_Italic.ttf"),
    )
    for suffix, *names in faces:
        candidates = (directory / name for directory in directories for name in names)
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError("Install Times New Roman or set TNR_FONT_DIR to its font directory.")
        pdfmetrics.registerFont(TTFont(FONT + suffix, str(path)))
    pdfmetrics.registerFontFamily(
        FONT, normal=FONT, bold=FONT + "-Bold", italic=FONT + "-Italic",
        boldItalic=FONT + "-BoldItalic",
    )


styles = getSampleStyleSheet()
styles["Normal"].fontName = FONT
for name in ("Title", "Heading1", "Heading2"):
    styles[name].fontName = FONT + "-Bold"
styles["Heading1"].fontSize = 15
styles["Heading1"].leading = 18
styles.add(ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=22, leading=25, spaceAfter=9))
styles.add(ParagraphStyle("Author", parent=styles["Normal"], alignment=TA_CENTER, spaceAfter=19))
styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontSize=11, leading=13.75, spaceAfter=8))
styles.add(ParagraphStyle("Caption", parent=styles["Normal"], fontSize=9, leading=11.5, spaceBefore=6, spaceAfter=10))
styles.add(ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.5, leading=10))
styles.add(ParagraphStyle("HeaderCell", parent=styles["Cell"], fontName=FONT + "-Bold"))
styles.add(ParagraphStyle("ReferenceHeading", parent=styles["Heading2"], fontSize=11, leading=14, spaceBefore=4, spaceAfter=3))
styles.add(ParagraphStyle("Reference", parent=styles["Cell"], leading=11, spaceAfter=2))
story = []


def paragraph(content, style="Body"):
    story.append(Paragraph(content, styles[style]))


def grid(headers, rows, widths):
    cells = [[Paragraph(str(value), styles["HeaderCell"]) for value in headers]]
    cells.extend([[Paragraph(str(value), styles["Cell"]) for value in row] for row in rows])
    table = Table(cells, colWidths=widths, repeatRows=1, hAlign="CENTER")
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), .45, colors.HexColor("#a3afbd")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde7f1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table)


def figure(filename):
    path = RESULTS / filename
    img = Image(str(path))
    width = PAGE_WIDTH - 28
    img.drawHeight = width * img.imageHeight / img.imageWidth
    img.drawWidth = width
    story.append(img)


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#a3afbd"))
    canvas.line(54, 41, 558, 41)
    canvas.setFont(FONT, 8)
    canvas.drawString(54, 28, "CSE 142  |  Homework 4")
    canvas.drawRightString(558, 28, str(doc.page))


def main():
    register_fonts()
    data = json.loads((RESULTS / "results.json").read_text())
    animals, text = data["animals"], data["newsgroups"]
    settings = data["settings"]
    animal_rows = animals["scores"]
    custom, mixture = "Custom K-Means", "Gaussian mixture"
    selected = animals["selected_counts"]
    text_rows = text["scores"]

    paragraph("Clustering Animals and<br/>Usenet Discussions", "ReportTitle")
    paragraph("Yingyi Huang | CSE 142", "Author")
    paragraph("1. Data and implementation", "Heading1")
    paragraph(
        f"For the animal experiment, clustering starts with {animals['samples']:,} unlabeled "
        "observations of weight in kilograms and length in centimeters [1]. To apply the same "
        f"methods to text, I used all {text['posts']:,} posts from the UCI Twenty Newsgroups "
        f"archive [2], which covers {text['groups']} discussion groups. The archive directories "
        "provide group labels used only to evaluate the resulting text clusters."
    )
    paragraph(
        "Three Python modules take the analysis from model fitting to the final report. "
        "The first, kmeans.py, provides the custom model. Its CustomKMeans.fit "
        "method initializes centers by sampling in "
        "proportion to the squared distance to the nearest chosen center. With the centers "
        "initialized, Lloyd iterations alternate nearest-center assignment and recomputation "
        "of cluster means. If a cluster is empty, its center is reseeded at a poorly "
        "represented sample. The iteration ends once assignments stabilize. From the run with the "
        "lowest inertia_, predict(X) uses cluster_centers_ to assign each "
        "row to its nearest center."
    )
    paragraph(
        "squared_distances evaluates the identity "
        "||<i>x</i> − <i>c</i>||² = ||<i>x</i>||² − 2<i>x</i>·<i>c</i> + ||<i>c</i>||², "
        "where <i>x</i> is a sample and <i>c</i> is a center. The corresponding code arrays "
        "are samples, sample_norms, and cluster_centers."
    )
    paragraph(
        f"The second module, run_experiments.py, compares the custom model with scikit-learn "
        f"KMeans and GaussianMixture using seed {settings['seed']}, {settings['n_init']} initializations, "
        f"and a {settings['max_iter']}-iteration limit for each model. For K-Means, the objective "
        "is the sum of squared Euclidean distances to assigned centers. In the mixture, "
        "expectation maximization estimates component weights, means, and covariances, after "
        "which each sample is assigned to its highest-posterior component [3, 4]. "
        "Finally, build_report.py turns the saved results into the tables and assembles "
        "them with the figures in this report."
    )
    paragraph("2. Animal cluster-count comparison", "Heading1")
    paragraph(
        "With weight and length standardized independently, each model was fitted for K = 2–8. "
        "The K-Means solutions were selected by maximizing mean silhouette, which measures "
        "distance-based cohesion and separation. For the full-covariance mixture, the selected "
        "fit was the one with the lowest Bayesian information criterion (BIC), which penalizes "
        "model complexity relative to likelihood."
    )
    rows = []
    for k in sorted({row["clusters"] for row in animal_rows}):
        first, second, third = [row for row in animal_rows if row["clusters"] == k]
        rows.append([k, f"{first['silhouette']:.3f}", f"{second['silhouette']:.3f}",
                     f"{third['silhouette']:.3f}", f"{third['bic']:,.1f}"])
    grid(["K", "Custom silhouette", "sklearn silhouette", "GMM silhouette", "GMM BIC"],
         rows, [40, 113, 113, 113, 125])
    paragraph("Table 1. Animal cluster selection on standardized features. Higher silhouette and lower BIC are preferred.", "Caption")

    story.append(PageBreak())
    paragraph("3. Animal cluster structure", "Heading1")
    figure("animal_clusters.png")
    paragraph("Figure 1. Selected solutions plotted in the original units. Crosses mark fitted centers or mixture means. Colors identify clusters within each panel.", "Caption")
    profiles = animals["profiles"]
    rows = []
    for name in (custom, mixture):
        first = True
        for row in profiles:
            if row["model"] == name:
                rows.append([name if first else "", row["cluster_id"], row["size"],
                             f"{row['weight_mean']:.1f}", f"{row['length_mean']:.1f}"])
                first = False
    grid(["Model", "Cluster ID", "Size", "Mean weight (kg)", "Mean length (cm)"],
         rows, [140, 70, 60, 117, 117])
    paragraph("Table 2. Empirical means of hard-assigned animals. The reference K-Means yields the same groups with IDs reversed.", "Caption")
    animal_discussion(animals, custom, mixture)
    paragraph("4. News feature construction", "Heading1")
    count, tfidf = text_rows[0], text_rows[3]
    paragraph(
        "Once post_body removes colon-containing lines before the first blank line, "
        "CountVectorizer records token counts and TfidfVectorizer applies inverse-document "
        "frequency weighting and L2 normalization. Both retain terms appearing in at least "
        f"{settings['text_min_df']} posts. TruncatedSVD then projects each matrix separately "
        f"to {count['dimensions']} dimensions, giving all three models the same input for a "
        "given representation. "
        "The mixture uses diagonal covariance in text space [4]."
    )
    grid(["Input", "Vocabulary", "Zero vectors", "SVD dimensions", "Variance retained"],
         [[row["representation"], f"{row['vocabulary']:,}", row["zero_vectors"], row["dimensions"],
           f"{row['explained_variance']:.1%}"] for row in (count, tfidf)],
         [86, 98, 100, 103, 117])
    paragraph("Table 3. Text matrix characteristics before and after projection.", "Caption")

    story.append(PageBreak())
    paragraph("5. Agreement with newsgroup labels", "Heading1")
    paragraph(
        f"All text models request {text_rows[0]['clusters']} clusters. group_alignment "
        "computes normalized mutual information (NMI), adjusted Rand index (ARI), purity, "
        "and mean group concentration (the average fraction in each group's largest cluster). "
        "Closest pairs maximize cosine similarity between cluster assignment distributions."
    )
    rows = [[row["representation"], row["model"], f"{row['nmi']:.3f}", f"{row['ari']:.3f}",
             f"{row['purity']:.3f}", f"{row['mean_group_concentration']:.3f}",
             "yes" if row["converged"] else "no"] for row in text_rows]
    grid(["Input", "Model", "NMI", "ARI", "Purity", "Group conc.", "Converged"],
         rows, [61, 112, 50, 50, 57, 85, 89])
    paragraph("Table 4. Agreement with known groups. K-Means convergence is inferred from stopping below the iteration cap. Gaussian mixture convergence uses scikit-learn's fitted flag.", "Caption")
    figure("newsgroup_clusters.png")
    paragraph("Figure 2. Each bar shows how a discussion group's posts are distributed across clusters in the highest-NMI model for each representation. Colors mark cluster IDs within each panel.", "Caption")
    text_discussion(text_rows)
    paragraph("References", "ReferenceHeading")
    paragraph("[1] UC Santa Cruz, CSE 142. <i>Homework 4 animal measurements</i> (hw4_dataset.csv).", "Reference")
    paragraph('[2] Mitchell, T. (1997). <i>Twenty Newsgroups</i>. UCI Machine Learning Repository. '
              '<a href="https://doi.org/10.24432/C5C323" color="#24517d">doi:10.24432/C5C323</a>.', "Reference")
    paragraph('[3] Bishop, C. M. (2006). <i>Pattern Recognition and Machine Learning</i>, Ch. 9. '
              '<a href="https://link.springer.com/book/9780387310732" color="#24517d">Springer</a>.', "Reference")
    paragraph('[4] Scikit-learn developers. <i>Scikit-learn 1.7 User Guide</i>. '
              '<a href="https://scikit-learn.org/1.7/user_guide.html" color="#24517d">Online documentation</a>.', "Reference")
    doc = SimpleDocTemplate(
        str(HERE / "report.pdf"), pagesize=(612, 792), topMargin=41, bottomMargin=49,
        leftMargin=48, rightMargin=48, title="Clustering Animals and Usenet Discussions",
        author="Yingyi Huang",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer,
              canvasmaker=partial(Canvas, initialFontName=FONT))


def animal_discussion(animals, custom, mixture):
    selected = animals["selected_counts"]
    inertia = next(row["inertia"] for row in animals["scores"]
                   if row["model"] == custom and row["clusters"] == selected[custom])
    paragraph(
        f"The two K-Means panels in Figure 1 show the same light/heavy split at "
        f"K = {selected[custom]}. Despite the difference in cluster IDs, the assignments "
        f"agree and both fits have an inertia of {inertia:.2f}. At its BIC minimum "
        f"(K = {selected[mixture]}), the mixture resolves three lighter and two heavier "
        "groups. Its ability to capture differences in spread and orientation makes "
        "five a reasonable estimate of the number of distinct measurement groups."
    )
    paragraph(
        "Judging by weight and length, the lighter groups might include long-bodied reptiles "
        "such as large lizards, while the heavier groups might include hoofed mammals such "
        "as elk or zebras. These identities remain speculative with only two measurements."
    )


def text_discussion(rows):
    count = max((row for row in rows if row["representation"] == "Count"), key=lambda row: row["nmi"])
    tfidf = max((row for row in rows if row["representation"] == "TF-IDF"), key=lambda row: row["nmi"])
    count_groups = " and ".join(count["closest_groups"])
    tfidf_groups = " and ".join(tfidf["closest_groups"])
    paragraph(
        f"Switching to TF-IDF improves NMI, ARI and purity across all three models. "
        f"Even for the mixture, which achieves the highest NMI ({tfidf['nmi']:.3f}), "
        f"purity ({tfidf['purity']:.3f}) and group concentration "
        f"({tfidf['mean_group_concentration']:.3f}) indicate substantial mixing. The count "
        "bars help explain how K-Means can yield high concentration and low purity "
        "at the same time. Many groups send most of their posts to the same cluster. In the "
        f"highest-NMI count solution, <i>{count_groups}</i> are closest (cosine "
        f"{count['pair_cosine']:.4f}). For TF-IDF, the closest pair is <i>{tfidf_groups}</i> "
        f"(cosine {tfidf['pair_cosine']:.4f}). Shared clusters can give even different "
        "topics a high cosine similarity in the count solution."
    )
    paragraph(
        "The vocabulary cutoff, projection, covariance structure and iteration budget also affect "
        "these comparisons. Quoted replies and cross-posts may also reduce group agreement. "
        "Taken together, the animal results suggest two broad groups and five finer ones, "
        "while TF-IDF improves agreement with newsgroup labels despite substantial overlap."
    )


if __name__ == "__main__":
    main()
