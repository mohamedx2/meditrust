"""Génère le rapport académique MediTrust (Word) à partir des résultats réels du projet.

Usage : python report/build_report.py   (après src/eda.py et src/train.py)
"""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
OUT = ROOT / "report" / "Rapport_MediTrust.docx"

eda = json.loads((RES / "eda_summary.json").read_text(encoding="utf-8"))
mt = json.loads((RES / "meditrust_summary.json").read_text(encoding="utf-8"))
cmp_ = pd.read_csv(RES / "model_comparison.csv")
imp = pd.read_csv(RES / "permutation_importance.csv")
sel, selo, mtm = mt["selective_test"], mt["selective_train_oof"], mt["meditrust_test"]
ACCENT = RGBColor(0x26, 0x46, 0x53)


def pct(x, d=2):
    return f"{100 * x:.{d}f} %".replace(".", ",")


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


row = lambda name: cmp_.loc[cmp_.model == name].iloc[0]
best_single = cmp_.iloc[:-1].sort_values(["test_accuracy", "test_roc_auc"], ascending=False).iloc[0]

# ------------------------------------------------------------------ workflow
def workflow_figure(path):
    steps = [("1. Collecte", "WDBC (UCI)\n569 patientes\n30 variables"),
             ("2. Exploration", "Statistiques,\ncorrélations, ACP"),
             ("3. Prétraitement", "Recodage cible,\nsplit stratifié 80/20,\nstandardisation"),
             ("4. Modélisation", "6 modèles +\nGridSearchCV\n(5 plis)"),
             ("5. MediTrust", "Ensemble soft-vote\n+ calibration Platt\n+ 2 seuils d'abstention"),
             ("6. Évaluation", "CV 10 plis, test,\nROC, ECE, Brier,\nrisque-couverture"),
             ("7. Explicabilité", "Permutation (globale)\nOcclusion (locale)"),
             ("8. Déploiement", "Application Flask\n+ API REST")]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 4); ax.set_ylim(0, 2); ax.axis("off")
    pos = [(i % 4, 1 - i // 4) for i in range(8)]
    for (t, d), (x, y) in zip(steps, pos):
        c = "#e76f51" if "MediTrust" in t else "#264653"
        ax.add_patch(plt.Rectangle((x + .06, y + .12), .82, .76, fc="white", ec=c, lw=2, zorder=2))
        ax.add_patch(plt.Rectangle((x + .06, y + .66), .82, .22, fc=c, ec=c, lw=2, zorder=2))
        ax.text(x + .47, y + .77, t, ha="center", va="center", color="white", fontsize=11, weight="bold", zorder=3)
        ax.text(x + .47, y + .39, d, ha="center", va="center", fontsize=9.5, zorder=3)
    arrow = dict(arrowstyle="-|>", color="#555", lw=1.6)
    for i in range(3):
        ax.annotate("", (i + 1.06, 1.5), (i + .88, 1.5), arrowprops=arrow)
        ax.annotate("", (i + 1.06, .5), (i + .88, .5), arrowprops=arrow)
    ax.annotate("", (.47, .88), (3.47, 1.12), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.6,
                                                             connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


workflow_figure(FIG / "00_workflow.png")

# ------------------------------------------------------------------ helpers docx
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.2)

st = doc.styles["Normal"]
st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.2
for lvl, size, before in ((1, 18, 0), (2, 14, 14), (3, 12.5, 10)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = ACCENT
    rf = h.element.rPr.find(qn("w:rFonts"))
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf is not None and rf.get(qn(a)):
            del rf.attrib[qn(a)]
    h.element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    h.element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    h.paragraph_format.space_before = Pt(before); h.paragraph_format.space_after = Pt(8)
    h.paragraph_format.keep_with_next = True
cap = doc.styles["Caption"]
cap.font.name = "Times New Roman"; cap.font.size = Pt(10); cap.font.italic = True
cap.font.color.rgb = RGBColor(0x44, 0x44, 0x44); cap.font.bold = False


def field(paragraph, instr, placeholder=""):
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r._r.append(b)
    r2 = paragraph.add_run()
    t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = instr; r2._r.append(t)
    r3 = paragraph.add_run()
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); r3._r.append(s)
    paragraph.add_run(placeholder)
    r4 = paragraph.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r4._r.append(e)


def P(text="", bold_prefix=None, align="justify", style=None, size=None, italic=False):
    p = doc.add_paragraph(style=style)
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    # support **gras** minimal
    parts = text.split("**")
    for i, part in enumerate(parts):
        r = p.add_run(part); r.bold = i % 2 == 1; r.italic = italic
        if size: r.font.size = Pt(size)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True; p.add_run(it[1])
        else:
            parts = it.split("**")
            for i, part in enumerate(parts):
                p.add_run(part).bold = i % 2 == 1


def H(text, lvl=1):
    if lvl == 1:
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    return doc.add_heading(text, lvl)


def caption(kind, text):
    p = doc.add_paragraph(style="Caption"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if kind == "Tableau":
        p.paragraph_format.keep_with_next = True
    p.add_run(f"{kind} ")
    field(p, f" SEQ {kind} \\* ARABIC ", "1")
    p.add_run(f" : {text}")


def figure(name, text, width=15):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    caption("Figure", text)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def table(header, rows, text, widths=None, size=9.5, highlight_last=False):
    caption("Tableau", text)
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h)
        r.bold = True; r.font.size = Pt(size); r.font.color.rgb = RGBColor(255, 255, 255); shade(c, "264653")
    for k, rw in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(rw):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            if highlight_last and k == len(rows) - 1:
                r.bold = True; shade(cells[i], "FBE3DA")
            elif k % 2:
                shade(cells[i], "F2F5F6")
    for k, rw in enumerate(t.rows):
        trPr = rw._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if k == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        if k < len(t.rows) - 1:
            for c in rw.cells:
                for para in c.paragraphs:
                    para.paragraph_format.keep_with_next = True
    if widths:
        for rw in t.rows:
            for i, w in enumerate(widths):
                rw.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


# ================================================================== 1. PAGE DE GARDE
def centered(text, size, bold=False, color=None, after=6, italic=False):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; r.italic = italic
    if color: r.font.color.rgb = color
    return p


centered("[Nom de l'Université / de l'École]", 14, True)
centered("[Département / Filière] — Intelligence Artificielle & Data Science", 12, after=2)
centered("Année universitaire 2025 – 2026", 12, after=60)
centered("RAPPORT DE MINI-PROJET", 16, True, ACCENT, after=18)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
pPr = p._p.get_or_add_pPr(); bdr = OxmlElement("w:pBdr")
for side in ("top", "bottom"):
    e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "12"); e.set(qn("w:space"), "8"); e.set(qn("w:color"), "264653"); bdr.append(e)
pPr.append(bdr)
r = p.add_run("MediTrust"); r.font.size = Pt(30); r.bold = True; r.font.color.rgb = ACCENT
p.add_run().add_break()
r = p.add_run("Un système d'aide au diagnostic du cancer du sein calibré, explicable\net capable de s'abstenir en cas d'incertitude")
r.font.size = Pt(15); r.font.color.rgb = ACCENT
centered("", 12, after=50)
centered("Réalisé par :", 12, True, after=2)
centered("[Prénom NOM]  —  [Prénom NOM]", 12, after=24)
centered("Encadré par :", 12, True, after=2)
centered("[Pr. / Dr. Prénom NOM]", 12, after=60)
centered("Date de soutenance : [JJ/MM/2026]", 11, italic=True)

# ================================================================== 2. RÉSUMÉ / ABSTRACT
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
h = doc.add_paragraph(); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = h.add_run("Résumé"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
P(f"Le cancer du sein est le cancer le plus fréquent chez la femme, et la fiabilité du diagnostic posé à partir "
  f"d'une ponction à l'aiguille fine conditionne toute la prise en charge. De nombreux travaux appliquent "
  f"l'apprentissage automatique à ce problème et rapportent des exactitudes supérieures à 95 %, mais ils "
  f"ignorent presque tous trois exigences cliniques : la fiabilité des probabilités (calibration), "
  f"l'explication des décisions et la possibilité pour le modèle de reconnaître ses propres doutes. "
  f"Ce mini-projet propose **MediTrust**, un système qui répond à ces trois exigences. Sur le jeu de données "
  f"Wisconsin Diagnostic Breast Cancer ({eda['n_samples']} patientes, {eda['n_features']} variables), six algorithmes "
  f"(régression logistique, k-NN, SVM, Random Forest, XGBoost, MLP) sont optimisés puis combinés en un "
  f"ensemble calibré par la méthode de Platt. Une règle de décision sélective à deux seuils, fixés sans "
  f"utiliser le jeu de test, classe chaque cas en « bénigne », « maligne » ou « renvoi au médecin ». "
  f"Sur le jeu de test, MediTrust atteint une exactitude de {pct(mtm['accuracy'])}, une AUC de {num(mtm['roc_auc'])} "
  f"et le meilleur score de Brier ({num(mtm['brier'], 4)}). En mode sélectif, il décide seul {pct(sel['coverage'], 1)} des cas "
  f"avec une exactitude de {pct(sel['accuracy_on_auto'])} et transmet {sel['n_referred']} cas ambigus au médecin. "
  f"Le système est déployé sous forme d'application web Flask qui affiche, pour chaque patiente, la décision, "
  f"la probabilité et les variables les plus influentes.")
P("Mots-clés : cancer du sein, apprentissage automatique, calibration, classification sélective, "
  "abstention, explicabilité, ensemble learning, aide au diagnostic.", italic=True)

h = doc.add_paragraph(); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
h.paragraph_format.space_before = Pt(18)
r = h.add_run("Abstract"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
P(f"Breast cancer is the most common cancer in women, and the reliability of fine-needle-aspiration diagnosis "
  f"drives the whole care pathway. Many studies apply machine learning to this task and report accuracies above "
  f"95 %, yet most of them overlook three clinical requirements: trustworthy probabilities (calibration), "
  f"explanations of each decision, and the ability of the model to recognise its own uncertainty. This mini-project "
  f"introduces **MediTrust**, a system that addresses all three. On the Wisconsin Diagnostic Breast Cancer dataset "
  f"({eda['n_samples']} patients, {eda['n_features']} features), six algorithms (logistic regression, k-NN, SVM, Random "
  f"Forest, XGBoost, MLP) are tuned and combined into a Platt-calibrated soft-voting ensemble. A two-threshold "
  f"selective decision rule, set without touching the test data, labels each case as benign, malignant, or "
  f"\"refer to a physician\". On the held-out test set MediTrust reaches {100 * mtm['accuracy']:.2f} % accuracy, an AUC "
  f"of {mtm['roc_auc']:.3f} and the best Brier score ({mtm['brier']:.4f}). In selective mode it decides "
  f"{100 * sel['coverage']:.1f} % of the cases on its own with {100 * sel['accuracy_on_auto']:.2f} % accuracy and refers "
  f"{sel['n_referred']} ambiguous cases to the physician. The system is deployed as a Flask web application that shows "
  f"the decision, the probability and the most influential features for each patient.")
P("Keywords: breast cancer, machine learning, calibration, selective classification, reject option, "
  "explainability, ensemble learning, clinical decision support.", italic=True)

# ================================================================== 3. TABLE DES MATIÈRES
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
h = doc.add_paragraph(); r = h.add_run("Table des matières"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
field(doc.add_paragraph(), ' TOC \\o "1-3" \\h \\z \\u ', "Clic droit → « Mettre à jour les champs » pour générer la table.")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
h = doc.add_paragraph(); r = h.add_run("Liste des figures"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
field(doc.add_paragraph(), ' TOC \\h \\z \\c "Figure" ', "Mettre à jour les champs.")
h = doc.add_paragraph(); h.paragraph_format.space_before = Pt(18)
r = h.add_run("Liste des tableaux"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
field(doc.add_paragraph(), ' TOC \\h \\z \\c "Tableau" ', "Mettre à jour les champs.")
h = doc.add_paragraph(); h.paragraph_format.space_before = Pt(18)
r = h.add_run("Liste des abréviations"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
abbr = [("AUC", "Area Under the ROC Curve (aire sous la courbe ROC)"), ("ACP", "Analyse en Composantes Principales"),
        ("CV", "Validation croisée (Cross-Validation)"), ("ECE", "Expected Calibration Error"),
        ("FNA", "Fine Needle Aspiration (ponction à l'aiguille fine)"), ("k-NN", "k plus proches voisins"),
        ("MLP", "Perceptron multicouche"), ("RF", "Random Forest (forêt aléatoire)"),
        ("ROC", "Receiver Operating Characteristic"), ("SVM", "Support Vector Machine (machine à vecteurs de support)"),
        ("WDBC", "Wisconsin Diagnostic Breast Cancer")]
for a, d in abbr:
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"{a}\t"); r.bold = True; p.add_run(d)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(2.5))

# ================================================================== 4. INTRODUCTION GÉNÉRALE
H("Introduction générale")
P("Avec environ 2,3 millions de nouveaux cas et 670 000 décès estimés en 2022, le cancer du sein est le cancer "
  "le plus diagnostiqué chez la femme dans le monde (Bray et al., 2024). Le pronostic dépend fortement de la "
  "précocité et de l'exactitude du diagnostic. La ponction à l'aiguille fine (Fine Needle Aspiration, FNA) est un "
  "examen peu invasif et peu coûteux : on prélève des cellules de la masse suspecte, on les observe au microscope "
  "et le cytopathologiste juge si elles sont bénignes ou malignes. Ce jugement reste en partie subjectif et varie "
  "d'un observateur à l'autre.")
P("Dès les années 1990, Street, Wolberg et Mangasarian (1993) ont montré qu'on peut numériser l'image de la "
  "ponction, mesurer automatiquement la forme des noyaux cellulaires et confier la décision à un algorithme. "
  "Depuis, le jeu de données qu'ils ont publié (WDBC) est devenu une référence, et des centaines d'études y "
  "rapportent des exactitudes de 95 à 99 %. Pourtant, une exactitude élevée ne suffit pas à rendre un outil utilisable "
  "en clinique. Un médecin a besoin de savoir **à quel point** le modèle est sûr de lui, **pourquoi** il décide, et "
  "surtout **quand il ne faut pas lui faire confiance**. Un modèle exact à 97 % se trompe encore sur trois patientes "
  "sur cent, et il le fait sans prévenir.")
P("Ce mini-projet part de ce constat. Nous proposons **MediTrust**, un système d'aide au diagnostic qui ne se "
  "contente pas de prédire : il produit des probabilités calibrées, explique chaque décision et s'abstient — en "
  "renvoyant le cas au médecin — lorsque son niveau de confiance est insuffisant. L'idée centrale est que la "
  "machine et le médecin se répartissent le travail : la machine traite les cas évidents, le médecin concentre son "
  "attention sur les cas difficiles.")
P("Le rapport est organisé en quatre chapitres. Le premier présente le cadre du projet ; le deuxième dresse l'état "
  "de l'art ; le troisième décrit la méthodologie ; le quatrième présente l'implémentation, les résultats et leur "
  "discussion. Une conclusion résume les apports et ouvre des perspectives.")

# ================================================================== CHAPITRE 1
H("Chapitre 1 : Cadre du projet")
H("1.1 Contexte du projet", 2)
P("Ce travail est un mini-projet académique du module d'Intelligence Artificielle et de Data Science. Il porte sur "
  "un problème de **classification binaire supervisée** en santé : à partir de 30 mesures décrivant les noyaux "
  "cellulaires d'une ponction mammaire, prédire si la tumeur est bénigne ou maligne.")
P("Le domaine médical impose des contraintes plus fortes que la plupart des applications de l'IA. Les erreurs n'ont "
  "pas le même coût : manquer une tumeur maligne (faux négatif) retarde un traitement vital, alors qu'une fausse "
  "alerte (faux positif) provoque de l'anxiété et des examens supplémentaires. Les décisions doivent pouvoir être "
  "justifiées devant le patient et le médecin. Enfin, l'outil doit s'intégrer dans le travail du praticien sans le "
  "remplacer (Topol, 2019).")
H("1.2 Problématique", 2)
P("Comment concevoir un classifieur qui soit non seulement performant, mais aussi **digne de confiance** dans un "
  "contexte clinique, c'est-à-dire capable de quantifier correctement son incertitude, d'expliquer ses décisions et "
  "de déléguer au médecin les cas où il risque de se tromper ?")
H("1.3 Objectifs de l'étude", 2)
bullets([("Objectif 1 — ", "Comparer rigoureusement six familles d'algorithmes de classification sur le jeu WDBC, avec optimisation des hyperparamètres et validation croisée."),
         ("Objectif 2 — ", "Construire un modèle d'ensemble dont les probabilités sont calibrées, et mesurer cette calibration (ECE, score de Brier, diagrammes de fiabilité)."),
         ("Objectif 3 — ", "Concevoir une règle de décision sélective à trois issues (bénigne / maligne / renvoi au médecin) dont les seuils sont fixés à partir de contraintes cliniques explicites."),
         ("Objectif 4 — ", "Expliquer les décisions au niveau global (variables les plus importantes) et au niveau de chaque patiente."),
         ("Objectif 5 — ", "Déployer le système dans une application web utilisable et une API REST.")])
H("1.4 Justification de l'importance du projet en IA et Data Science", 2)
P("Le projet relève de plusieurs enjeux actuels de l'IA :")
bullets(["**IA de confiance.** Les réglementations récentes (par exemple le règlement européen sur l'IA) classent les "
         "dispositifs médicaux fondés sur l'IA comme systèmes « à haut risque » et exigent transparence et supervision "
         "humaine. Une option de rejet et des explications répondent directement à ces exigences.",
         "**Calibration.** Les modèles modernes sont souvent mal calibrés : leur « 90 % de confiance » ne correspond pas à "
         "90 % de réussite (Guo et al., 2017). En médecine, une probabilité mal calibrée induit le médecin en erreur.",
         "**Collaboration humain–machine.** La classification sélective (Chow, 1970 ; Geifman & El-Yaniv, 2017) permet "
         "de réduire fortement les erreurs en ne déléguant au médecin qu'une petite fraction des cas.",
         "**Pédagogie.** Le projet couvre toute la chaîne de la Data Science : collecte, exploration, prétraitement, "
         "modélisation, évaluation, explicabilité et déploiement."])
H("1.5 Structure du rapport", 2)
P("Le chapitre 2 passe en revue la littérature sur le diagnostic automatique du cancer du sein, la calibration, la "
  "classification sélective et l'explicabilité, puis identifie les lacunes. Le chapitre 3 détaille le workflow, les "
  "données, le prétraitement, les algorithmes et les métriques. Le chapitre 4 décrit l'environnement de travail, "
  "présente et discute les résultats, les compare aux travaux antérieurs et en expose les limites.")

# ================================================================== CHAPITRE 2
H("Chapitre 2 : État de l'art")
H("2.1 Revue de la littérature pertinente", 2)
H("2.1.1 Apprentissage automatique et diagnostic du cancer", 3)
P("L'apprentissage automatique est utilisé depuis plus de trente ans pour le diagnostic et le pronostic des cancers. "
  "Kourou et al. (2015) recensent les principales approches — réseaux de neurones, SVM, arbres de décision, réseaux "
  "bayésiens — et notent que la plupart des études optimisent l'exactitude sur des jeux de taille modeste, avec un "
  "risque de surestimation des performances lorsque la validation n'est pas rigoureuse.")
H("2.1.2 Calibration des probabilités", 3)
P("Un classifieur est dit calibré si, parmi les cas auxquels il attribue une probabilité de 0,8, environ 80 % sont "
  "effectivement positifs. Niculescu-Mizil et Caruana (2005) ont montré que les SVM et le boosting produisent des "
  "scores mal calibrés, que l'on peut corriger par la méthode de Platt (1999), qui ajuste une sigmoïde sur les scores, "
  "ou par régression isotonique. Guo et al. (2017) ont montré que les réseaux de neurones profonds sont souvent "
  "trop confiants. La calibration se mesure par l'erreur de calibration attendue (ECE ; Naeini et al., 2015) et le "
  "score de Brier.")
H("2.1.3 Classification sélective (option de rejet)", 3)
P("Chow (1970) a formalisé le compromis entre taux d'erreur et taux de rejet : en s'abstenant sur les cas les plus "
  "incertains, un classifieur réduit son erreur sur les cas qu'il accepte. Geifman et El-Yaniv (2017) ont repris cette "
  "idée pour les réseaux profonds et introduit la courbe risque-couverture. En imagerie médicale, Leibig et al. "
  "(2017) ont montré qu'en renvoyant à un expert les images de rétinopathie diabétique les plus incertaines, on "
  "améliore nettement la performance sur les cas restants.")
H("2.1.4 Explicabilité", 3)
P("Les méthodes post-hoc comme LIME (Ribeiro et al., 2016) et SHAP (Lundberg & Lee, 2017) expliquent les prédictions "
  "d'un modèle « boîte noire » en estimant la contribution de chaque variable. L'importance par permutation (Breiman, "
  "2001) mesure la baisse de performance lorsqu'on brouille une variable. Rudin (2019) défend toutefois l'usage de "
  "modèles intrinsèquement interprétables dans les décisions à fort enjeu, ce qui invite à confronter les modèles "
  "complexes à des références simples comme la régression logistique.")
H("2.2 Présentation des travaux antérieurs sur le jeu WDBC", 2)
P("Le tableau suivant résume quelques travaux représentatifs. Les protocoles (découpage, validation, version du jeu "
  "de données) diffèrent, ce qui rend les comparaisons directes délicates.")
table(["Référence", "Données", "Méthode", "Performance rapportée", "Calibration / rejet / explication"],
      [["Street et al. (1993) ; Wolberg et al. (1994)", "WDBC (569)", "Arbre multi-surfaces (MSM-T), 3 variables", "≈ 97,5 % (CV 10 plis)", "Non / Non / Partielle"],
       ["Akay (2009)", "WBCD original (699)", "SVM + sélection F-score", "99,51 %", "Non / Non / Non"],
       ["Asri et al. (2016)", "WBCD original (699)", "SVM, C4.5, NB, k-NN", "97,13 % (SVM)", "Non / Non / Non"],
       ["Agarap (2018)", "WDBC (569)", "GRU-SVM, MLP, Softmax…", "99,04 % (MLP), 93,75 % (GRU-SVM)", "Non / Non / Non"],
       ["Leibig et al. (2017)", "Rétinopathie (images)", "Réseaux bayésiens, renvoi des cas incertains", "Gain d'AUC sur cas retenus", "Oui (incertitude) / Oui / Non"]],
      "Synthèse de travaux antérieurs", widths=[3.6, 2.4, 3.6, 3.2, 3.2], size=9)
H("2.3 Identification des lacunes", 2)
bullets(["**L'exactitude comme seul critère.** La quasi-totalité des travaux sur WDBC ne rapportent que l'exactitude "
         "(parfois sensibilité et spécificité), sans mesurer la qualité des probabilités.",
         "**Pas d'option de rejet.** Les modèles décident toujours, y compris sur les cas ambigus, alors que la "
         "classification sélective est bien établie dans d'autres domaines médicaux.",
         "**Seuils non justifiés cliniquement.** Le seuil de 0,5 est rarement remis en question, alors que les coûts "
         "des faux négatifs et des faux positifs sont très différents.",
         "**Risque de fuite d'information.** Certains travaux sélectionnent variables ou seuils sur toutes les données, "
         "ce qui gonfle les scores.",
         "**Peu de déploiement.** Les résultats restent dans des notebooks et ne sont pas présentés sous une forme "
         "utilisable par un praticien."])
P("MediTrust vise à combler ces lacunes en combinant, dans un même système reproductible, ensemble calibré, règle "
  "de décision sélective à seuils cliniques, explications globales et locales, et application web.")

# ================================================================== CHAPITRE 3
H("Chapitre 3 : Méthodologie")
H("3.1 Approche méthodologique (workflow)", 2)
P("La démarche suit huit étapes, résumées dans la figure ci-dessous. Le principe directeur est l'absence de fuite "
  "d'information : le jeu de test (20 %) est mis de côté dès le début et n'est utilisé qu'une seule fois, pour "
  "l'évaluation finale. Tous les choix (hyperparamètres, seuils) sont faits sur le jeu d'entraînement par validation "
  "croisée.")
figure("00_workflow.png", "Workflow méthodologique de MediTrust", 16)
H("3.2 Collecte des données", 2)
P(f"Nous utilisons le jeu **Wisconsin Diagnostic Breast Cancer** (WDBC), créé à l'Université du Wisconsin (Wolberg "
  f"et al., 1995) et diffusé par le UCI Machine Learning Repository. Il est accessible directement via scikit-learn "
  f"(fonction load_breast_cancer), ce qui garantit la reproductibilité. Chaque observation correspond à une image "
  f"numérisée d'une ponction à l'aiguille fine. Le contour de chaque noyau cellulaire est détecté, puis dix "
  f"caractéristiques sont mesurées. Pour chacune, on retient la moyenne sur tous les noyaux (mean), l'erreur-type "
  f"(error) et la pire valeur, c'est-à-dire la moyenne des trois plus grandes (worst), soit 30 variables.")
table(["Caractéristique", "Description"],
      [["radius", "Distance moyenne du centre aux points du contour"], ["texture", "Écart-type des niveaux de gris"],
       ["perimeter", "Périmètre du noyau"], ["area", "Surface du noyau"],
       ["smoothness", "Variation locale de la longueur des rayons"], ["compactness", "périmètre² / surface − 1"],
       ["concavity", "Sévérité des parties concaves du contour"], ["concave points", "Nombre de parties concaves du contour"],
       ["symmetry", "Symétrie du noyau"], ["fractal dimension", "« Approximation du littoral » − 1"]],
      "Les dix caractéristiques des noyaux cellulaires (chacune déclinée en mean / error / worst)", widths=[4, 11.5])
table(["Propriété", "Valeur"],
      [["Nombre de patientes", eda["n_samples"]], ["Nombre de variables explicatives", eda["n_features"]],
       ["Tumeurs malignes", f"{eda['n_malignant']} ({pct(eda['n_malignant'] / eda['n_samples'], 1)})"],
       ["Tumeurs bénignes", f"{eda['n_benign']} ({pct(eda['n_benign'] / eda['n_samples'], 1)})"],
       ["Valeurs manquantes", eda["n_missing"]], ["Doublons", eda["n_duplicates"]],
       ["Paires de variables corrélées à |r| > 0,9", eda["n_pairs_corr_gt_0.9"]]],
      "Caractéristiques générales du jeu WDBC", widths=[8, 6])
H("3.3 Analyse exploratoire", 2)
P(f"La classe maligne représente {pct(eda['n_malignant'] / eda['n_samples'], 1)} des cas : le jeu est modérément "
  f"déséquilibré, ce qui justifie un découpage stratifié et l'usage de métriques autres que l'exactitude.")
figure("01_class_distribution.png", "Distribution des classes", 9)
P(f"Les variables les plus corrélées à la malignité décrivent la taille et l'irrégularité du contour : worst concave "
  f"points (r = {num(eda['top_corr_with_target']['worst concave points'])}), worst perimeter "
  f"(r = {num(eda['top_corr_with_target']['worst perimeter'])}) et mean concave points "
  f"(r = {num(eda['top_corr_with_target']['mean concave points'])}). Ce résultat est cohérent avec la pathologie : les "
  f"noyaux des cellules cancéreuses sont plus gros et plus irréguliers.")
figure("02_target_correlation.png", "Corrélation de chaque variable avec la malignité", 11)
P(f"La matrice de corrélation révèle une forte redondance : {eda['n_pairs_corr_gt_0.9']} paires de variables ont une "
  f"corrélation absolue supérieure à 0,9 (par exemple rayon, périmètre et surface, liés géométriquement). Cette "
  f"multicolinéarité motive la régularisation des modèles linéaires et la prudence dans l'interprétation des "
  f"importances de variables.")
figure("03_correlation_matrix.png", "Matrice de corrélation des variables « mean »", 13)
figure("04_top_features_kde.png", "Distributions des six variables les plus discriminantes selon la classe", 15.5)
P(f"L'analyse en composantes principales montre que les deux premières composantes expliquent "
  f"{pct(eda['pca_explained_var_2'], 1)} de la variance et séparent déjà assez bien les deux classes, avec une zone "
  f"de recouvrement où se trouveront les cas difficiles. C'est précisément sur cette zone que porte l'option de rejet.")
figure("05_pca.png", "Projection des patientes sur les deux premières composantes principales", 11)
H("3.4 Prétraitement des données", 2)
bullets([("Recodage de la cible. ", "Dans scikit-learn, 0 = maligne et 1 = bénigne. Nous inversons ce codage pour que la classe positive (1) soit la tumeur maligne, ce qui rend la sensibilité directement interprétable."),
         ("Contrôle qualité. ", "Aucune valeur manquante ni aucun doublon : aucune imputation n'est nécessaire."),
         ("Découpage stratifié. ", f"80 % pour l'entraînement ({mt['n_train']} cas) et 20 % pour le test ({mt['n_test']} cas), en conservant la proportion de tumeurs malignes ; graine aléatoire fixée à 42."),
         ("Standardisation. ", "Les variables ont des échelles très différentes (area ≈ 650, smoothness ≈ 0,1). Un StandardScaler (moyenne 0, écart-type 1) est placé dans un Pipeline avec chaque modèle : il est réajusté sur chaque pli d'entraînement, ce qui évite toute fuite d'information."),
         ("Pas de sélection de variables. ", "Nous conservons les 30 variables et laissons la régularisation gérer la redondance, afin de ne pas introduire de biais de sélection.")])
H("3.5 Algorithmes d'IA et de Data Science utilisés", 2)
H("3.5.1 Modèles de référence", 3)
bullets([("Régression logistique : ", "modèle linéaire régularisé (L2), interprétable, servant de référence."),
         ("k plus proches voisins (k-NN) : ", "classe une patiente selon ses voisines les plus proches dans l'espace standardisé."),
         ("SVM à noyau RBF (Cortes & Vapnik, 1995) : ", "cherche une frontière de marge maximale dans un espace transformé."),
         ("Random Forest (Breiman, 2001) : ", "agrégation de nombreux arbres de décision entraînés sur des échantillons bootstrap."),
         ("XGBoost (Chen & Guestrin, 2016) : ", "boosting de gradient d'arbres, très performant sur données tabulaires."),
         ("Perceptron multicouche (MLP) : ", "réseau de neurones à une ou deux couches cachées, régularisé par pénalité L2.")])
grid = [[r.model, ", ".join(f"{k} = {v}" for k, v in ast.literal_eval(r.best_params).items())]
        for r in cmp_.iloc[:-1].itertuples()]
P("Les hyperparamètres de chaque modèle sont optimisés par recherche exhaustive (GridSearchCV) avec une validation "
  "croisée stratifiée à 5 plis sur le jeu d'entraînement, en maximisant l'AUC. Les valeurs retenues sont données "
  "ci-dessous.")
table(["Modèle", "Hyperparamètres retenus"], grid, "Hyperparamètres optimaux trouvés par GridSearchCV", widths=[4.5, 11])
H("3.5.2 Le système MediTrust", 3)
P("MediTrust se compose de trois briques :")
bullets([("Ensemble à vote souple. ", "Les cinq meilleurs modèles (régression logistique, SVM, Random Forest, XGBoost, MLP) sont combinés en moyennant leurs probabilités. Le k-NN, le moins performant, est écarté. Des modèles de natures différentes font des erreurs différentes, ce qui rend la moyenne plus robuste."),
         ("Calibration de Platt. ", "L'ensemble est enveloppé dans un CalibratedClassifierCV (méthode sigmoïde, 5 plis) qui apprend à transformer les scores bruts en probabilités fiables."),
         ("Décision sélective à deux seuils. ", "Soit p la probabilité calibrée de malignité. Si p < t_bas, la tumeur est déclarée bénigne ; si p > t_haut, elle est déclarée maligne ; entre les deux, le cas est renvoyé au médecin.")])
P(f"Les seuils sont choisis à partir de deux contraintes cliniques explicites, sur les probabilités **hors-plis** "
  f"obtenues par validation croisée à 10 plis sur le jeu d'entraînement (le test n'est jamais utilisé) : au plus 1 % "
  f"des tumeurs malignes peuvent être déclarées bénignes, et au plus 1 % des tumeurs bénignes peuvent être déclarées "
  f"malignes. On obtient **t_bas = {num(mt['t_low'])}** et **t_haut = {num(mt['t_high'])}**. Le seuil bas est très faible, "
  f"ce qui traduit l'asymétrie des coûts : on n'écarte une malignité que lorsque la probabilité est très basse.")
H("3.5.3 Explicabilité", 3)
bullets([("Globale — importance par permutation. ", "Pour chaque variable, on mélange ses valeurs dans le jeu de test (30 répétitions) et on mesure la baisse d'AUC de MediTrust. Plus la baisse est forte, plus le modèle dépend de la variable."),
         ("Locale — occlusion. ", "Pour une patiente donnée, on remplace successivement chaque variable par sa médiane (calculée sur l'entraînement) et on mesure la variation de la probabilité prédite. Cette méthode est simple, indépendante du modèle et rapide (30 prédictions par patiente), ce qui permet de l'afficher en temps réel dans l'application.")])
H("3.6 Méthodes d'évaluation des performances", 2)
table(["Métrique", "Définition", "Intérêt clinique"],
      [["Exactitude", "(VP + VN) / N", "Performance globale"],
       ["Sensibilité (rappel)", "VP / (VP + FN)", "Part des cancers détectés — critique"],
       ["Spécificité", "VN / (VN + FP)", "Évite les fausses alertes"],
       ["Précision", "VP / (VP + FP)", "Fiabilité d'un diagnostic « maligne »"],
       ["F1-score", "Moyenne harmonique précision / rappel", "Équilibre sur classe minoritaire"],
       ["AUC-ROC", "Aire sous la courbe ROC", "Pouvoir discriminant, indépendant du seuil"],
       ["Score de Brier", "Moyenne de (p − y)²", "Qualité globale des probabilités"],
       ["ECE", "Écart moyen confiance / fréquence (10 classes)", "Calibration des probabilités"],
       ["Couverture", "Part des cas décidés automatiquement", "Charge de travail évitée au médecin"],
       ["Risque sélectif", "Taux d'erreur sur les cas décidés", "Fiabilité des décisions automatiques"]],
      "Métriques d'évaluation", widths=[3.5, 6, 6])
P("Chaque modèle est évalué de deux façons : par validation croisée stratifiée à 10 plis sur le jeu d'entraînement "
  "(moyenne et écart-type, pour juger la stabilité), puis une seule fois sur le jeu de test.")

# ================================================================== CHAPITRE 4
H("Chapitre 4 : Implémentation")
H("4.1 Environnement de travail", 2)
import platform, sklearn, numpy, xgboost, flask, matplotlib as mpl
table(["Composant", "Choix / version"],
      [["Système", f"{platform.system()} {platform.release()}"], ["Langage", f"Python {platform.python_version()}"],
       ["Calcul scientifique", f"NumPy {numpy.__version__}, pandas {pd.__version__}"],
       ["Apprentissage automatique", f"scikit-learn {sklearn.__version__}, XGBoost {xgboost.__version__}"],
       ["Visualisation", f"Matplotlib {mpl.__version__}, Seaborn"], ["Application web", f"Flask {__import__('importlib.metadata').metadata.version('flask')}, HTML/CSS"],
       ["Sérialisation", "joblib"], ["Rapport", "python-docx"]],
      "Environnement logiciel", widths=[5, 10])
P("Le code est organisé en modules réutilisables :")
table(["Fichier", "Rôle"],
      [["src/common.py", "Chemins, chargement et recodage des données, métriques (dont ECE)"],
       ["src/eda.py", "Analyse exploratoire et figures 1 à 5"],
       ["src/train.py", "Optimisation, évaluation, MediTrust, seuils sélectifs, explicabilité, figures 6 à 12"],
       ["app/app.py", "Application web Flask et API REST /api/predict"],
       ["app/templates/index.html", "Interface utilisateur"],
       ["report/build_report.py", "Génération automatique de ce rapport à partir des résultats"]],
      "Organisation du code source", widths=[5, 10])
P(f"L'ensemble du pipeline (exploration, optimisation de 6 modèles, validation croisée imbriquée de MediTrust et "
  f"explicabilité) s'exécute en environ {round(mt['runtime_s'])} secondes sur un ordinateur portable.")

H("4.2 Résultats", 2)
H("4.2.1 Comparaison des modèles", 3)
rows = []
for r in cmp_.itertuples():
    rows.append([r.model, f"{pct(r.cv_accuracy_mean)} ± {num(100 * r.cv_accuracy_std, 2)}", pct(r.test_accuracy),
                 pct(r.test_recall), pct(r.test_specificity), num(r.test_f1), num(r.test_roc_auc), num(r.test_brier, 4),
                 num(r.test_ece, 3)])
table(["Modèle", "Acc. CV 10 plis", "Acc. test", "Sensib.", "Spécif.", "F1", "AUC", "Brier", "ECE"], rows,
      "Performances des modèles (validation croisée sur l'entraînement, puis jeu de test)",
      widths=[3.6, 2.6, 1.6, 1.6, 1.6, 1.2, 1.3, 1.3, 1.2], size=8.5, highlight_last=True)
P(f"Tous les modèles dépassent 94 % d'exactitude, ce qui confirme que le problème est bien posé et que les "
  f"variables morphologiques sont très informatives. Parmi les modèles seuls, les meilleurs sur le test sont le SVM "
  f"et le MLP ({pct(row('SVM (RBF)').test_accuracy)}). La régression logistique obtient la meilleure exactitude en "
  f"validation croisée ({pct(row('Régression logistique').cv_accuracy_mean)}), ce qui montre qu'un modèle simple est "
  f"déjà très compétitif. Le k-NN est le moins bon, en particulier en sensibilité ({pct(row('k-NN').test_recall)}).")
P(f"**MediTrust obtient les meilleurs résultats sur le test** : exactitude {pct(mtm['accuracy'])}, sensibilité "
  f"{pct(mtm['recall'])}, spécificité {pct(mtm['specificity'])}, AUC {num(mtm['roc_auc'])}. Il ne commet que "
  f"{mtm['fn']} erreurs sur {mt['n_test']} patientes, toutes des faux négatifs, et aucune fausse alerte. Il a aussi le "
  f"meilleur score de Brier ({num(mtm['brier'], 4)}) et l'écart-type le plus faible en validation croisée "
  f"({num(100 * row('MediTrust (ensemble calibré)').cv_accuracy_std, 2)} points), ce qui traduit une plus grande stabilité.")
figure("06_cv_boxplot.png", "Distribution des exactitudes en validation croisée à 10 plis", 15)
figure("07_roc_curves.png", "Courbes ROC sur le jeu de test (zoom sur la zone utile)", 12)
figure("08_confusion_matrices.png", "Matrices de confusion au seuil 0,5 sur le jeu de test", 16)
H("4.2.2 Calibration", 3)
P(f"Les diagrammes de fiabilité montrent que tous les modèles sont raisonnablement calibrés sur ce jeu, avec des "
  f"ECE comprises entre {num(cmp_.test_ece.min())} et {num(cmp_.test_ece.max())}. MediTrust a le meilleur score de "
  f"Brier, mais son ECE ({num(mtm['ece'])}) n'est pas la plus faible : sur 114 cas de test, l'ECE est une mesure "
  f"bruitée (quelques patientes suffisent à la faire varier de plusieurs points), et la calibration sigmoïde tend à "
  f"« tasser » légèrement les probabilités extrêmes. Le score de Brier, qui combine discrimination et calibration, "
  f"reste le critère le plus fiable à cette taille d'échantillon.")
figure("09_calibration.png", "Diagrammes de fiabilité sur le jeu de test", 12)
H("4.2.3 Décision sélective : renvoi des cas incertains au médecin", 3)
table(["Indicateur", "Entraînement (hors-plis)", "Test"],
      [["Seuils (t_bas ; t_haut)", f"{num(mt['t_low'])} ; {num(mt['t_high'])}", f"{num(mt['t_low'])} ; {num(mt['t_high'])}"],
       ["Cas décidés automatiquement", f"{selo['n_auto']} / {mt['n_train']}", f"{sel['n_auto']} / {mt['n_test']}"],
       ["Couverture", pct(selo["coverage"], 1), pct(sel["coverage"], 1)],
       ["Cas renvoyés au médecin", selo["n_referred"], sel["n_referred"]],
       ["Exactitude sur les cas décidés", pct(selo["accuracy_on_auto"]), pct(sel["accuracy_on_auto"])],
       ["Malignes déclarées bénignes", selo["missed_malignant_auto"], sel["missed_malignant_auto"]],
       ["Bénignes déclarées malignes", selo["false_alarm_auto"], sel["false_alarm_auto"]],
       ["Erreurs sans abstention (seuil 0,5)", selo["errors_if_no_abstention"], sel["errors_if_no_abstention"]],
       ["Erreurs interceptées par le renvoi", selo["referred_that_were_errors"], sel["referred_that_were_errors"]]],
      "Résultats de la décision sélective de MediTrust", widths=[7, 4.5, 3.5])
P(f"Sur le jeu de test, MediTrust décide seul {sel['n_auto']} cas sur {mt['n_test']} ({pct(sel['coverage'], 1)}) avec "
  f"une exactitude de {pct(sel['accuracy_on_auto'])}, et renvoie {sel['n_referred']} cas au médecin. Parmi les "
  f"{sel['errors_if_no_abstention']} erreurs qu'il aurait commises au seuil 0,5, {sel['referred_that_were_errors']} "
  f"est interceptée par le renvoi. Il reste une tumeur maligne déclarée bénigne : sa probabilité prédite est "
  f"inférieure au seuil bas, ce qui en fait une erreur « confiante », la plus difficile à éviter. Sur le jeu "
  f"d'entraînement (hors-plis), les contraintes de 1 % sont respectées par construction et la couverture est de "
  f"{pct(selo['coverage'], 1)}.")
P("La courbe risque-couverture (figure suivante, à gauche) montre que si l'on accepte de renvoyer environ 20 % des "
  "cas, le taux d'erreur sur les cas restants tombe à zéro sur ce jeu de test. L'histogramme de droite montre la "
  "séparation nette des deux classes et la position de la zone de renvoi.")
figure("10_selective_prediction.png", "Compromis risque-couverture et zones de décision de MediTrust", 16)
H("4.2.4 Explicabilité", 3)
top5 = imp.head(5)
P("L'importance par permutation indique les variables dont MediTrust dépend le plus : " +
  ", ".join(f"{r.feature} ({num(r.importance, 4)})" for r in top5.itertuples()) +
  ". On retrouve des mesures de texture, de taille et d'irrégularité du contour, en accord avec l'analyse "
  "exploratoire et avec les critères utilisés par les cytopathologistes. Les baisses d'AUC restent faibles (moins de "
  "0,004) : comme de nombreuses variables sont redondantes, brouiller l'une d'elles ne prive pas le modèle de "
  "l'information, que les autres variables continuent de porter.")
figure("11_permutation_importance.png", "Importance globale des variables (baisse d'AUC par permutation)", 12)
P("La figure suivante compare deux explications locales. À gauche, une tumeur maligne évidente (P = 0,98) : toutes les "
  "variables poussent dans le même sens, mais chaque contribution individuelle est faible, car l'information est "
  "redondante (remplacer une seule variable ne suffit pas à changer l'avis du modèle). À droite, un cas renvoyé au "
  "médecin (P = 0,05, juste au-dessus du seuil bas) : les indices sont contradictoires — une texture favorable à la "
  "bénignité, mais un rayon et des points concaves qui tirent vers la malignité. Ce conflit est exactement ce qui "
  "justifie l'intervention d'un expert.")
figure("12_local_explanations.png", "Explications locales par occlusion pour deux patientes du test", 16)
H("4.2.5 Application web", 3)
P("MediTrust est déployé sous la forme d'une application Flask. L'utilisateur saisit les 30 mesures (ou charge une "
  "patiente du jeu de test) ; l'application affiche la décision avec un code couleur (vert : bénigne, rouge : "
  "maligne, orange : renvoi au médecin), la probabilité sur une jauge montrant les deux seuils, les huit variables "
  "les plus influentes et un avertissement si certaines valeurs sortent de la plage observée à l'entraînement. Une "
  "API REST (POST /api/predict) renvoie le même résultat au format JSON pour une intégration dans un autre logiciel.")
figure("13_app_referral.png", "Application MediTrust — cas renvoyé au médecin", 16)
figure("14_app_malignant.png", "Application MediTrust — tumeur maligne détectée avec confiance", 16)

H("4.3 Discussion", 2)
H("4.3.1 Interprétation des résultats", 3)
P("Trois enseignements se dégagent. D'abord, sur un jeu tabulaire de cette taille, les écarts entre algorithmes "
  "sont faibles (une à trois patientes sur 114) : le choix du modèle compte moins que la rigueur du protocole. "
  "Ensuite, l'ensemble calibré apporte un gain modeste mais réel en exactitude, en score de Brier et surtout en "
  "stabilité. Enfin, l'apport principal de MediTrust n'est pas un point d'exactitude de plus, mais un **changement de "
  "nature de la sortie** : le système dit au médecin quels cas il peut traiter rapidement et lesquels méritent son "
  "attention, ce qui correspond à l'usage réel d'un outil d'aide à la décision.")
H("4.3.2 Analyse critique de la méthodologie", 3)
bullets(["**Points forts :** jeu de test isolé dès le départ ; prétraitement intégré aux pipelines ; seuils choisis "
         "sur des prédictions hors-plis ; contraintes cliniques explicites ; code entièrement reproductible (graine fixée).",
         "**Taille du test :** avec 114 cas, une seule erreur fait varier l'exactitude de 0,9 point. Les différences "
         "entre modèles ne sont pas statistiquement significatives ; une validation croisée répétée ou un test de "
         "McNemar seraient nécessaires pour conclure.",
         "**Seuils de 1 % :** avec environ 170 tumeurs malignes à l'entraînement, la contrainte « au plus 1 % » repose "
         "sur un ou deux cas ; le seuil bas est donc estimé avec une forte incertitude.",
         "**Explication par occlusion :** simple et rapide, mais elle sous-estime l'effet de variables corrélées "
         "(on le voit sur le cas malin) ; SHAP ou une occlusion par groupes de variables seraient plus fidèles."])
H("4.3.3 Comparaison avec les travaux antérieurs", 3)
table(["Travail", "Exactitude", "Calibration mesurée", "Option de rejet", "Explications", "Application"],
      [["Street et al. (1993)", "≈ 97,5 %", "Non", "Non", "Partielle", "Non"],
       ["Asri et al. (2016)*", "97,13 %", "Non", "Non", "Non", "Non"],
       ["Agarap (2018)", "99,04 %", "Non", "Non", "Non", "Non"],
       ["Akay (2009)*", "99,51 %", "Non", "Non", "Non", "Non"],
       ["MediTrust (ce travail)", f"{pct(mtm['accuracy'])} / {pct(sel['accuracy_on_auto'])} en sélectif", "Oui (ECE, Brier)", "Oui", "Globale + locale", "Oui (web + API)"]],
      "Comparaison qualitative avec les travaux antérieurs (* jeu WBCD original, 699 cas)",
      widths=[3.6, 3.4, 2.4, 2, 2.3, 2.3], size=8.5, highlight_last=True)
P("L'exactitude de MediTrust se situe dans la fourchette haute de la littérature, sans l'atteindre au maximum. "
  "Les résultats supérieurs à 99 % proviennent de protocoles différents (autre version du jeu, découpage 70/30 ou "
  "sélection de variables sur l'ensemble des données) et sont donc difficilement comparables. Surtout, aucun des "
  "travaux cités ne mesure la calibration ni ne propose de renvoi au médecin : sur ces deux dimensions, MediTrust "
  "apporte une contribution que la seule exactitude ne capture pas.")
H("4.3.4 Limites de l'étude", 3)
bullets(["**Données :** 569 patientes d'un seul centre, collectées au début des années 1990 ; rien ne garantit que les "
         "performances se transfèrent à d'autres hôpitaux, appareils d'imagerie ou populations.",
         "**Variables pré-calculées :** le système suppose que les 30 mesures sont déjà extraites ; il ne traite pas "
         "l'image brute.",
         "**Une seule partition train/test**, de petite taille, d'où une incertitude notable sur les résultats.",
         "**Erreur confiante résiduelle :** une tumeur maligne reste classée bénigne avec une probabilité faible ; "
         "l'option de rejet ne protège pas contre ce type d'erreur.",
         "**Pas de validation clinique :** l'outil n'a pas été évalué par des médecins ; il est pédagogique et ne doit "
         "pas être utilisé pour un diagnostic réel."])

# ================================================================== CONCLUSION
H("Conclusion")
H("Résumé des principales conclusions", 2)
P(f"Ce mini-projet a conduit à la conception et à la réalisation de MediTrust, un système d'aide au diagnostic du "
  f"cancer du sein fondé sur l'apprentissage automatique. Après une analyse exploratoire du jeu WDBC, six algorithmes "
  f"ont été optimisés et comparés selon un protocole sans fuite d'information. Leur combinaison en un ensemble "
  f"calibré atteint {pct(mtm['accuracy'])} d'exactitude et une AUC de {num(mtm['roc_auc'])} sur des données jamais "
  f"vues. La règle de décision sélective, dont les seuils découlent de contraintes cliniques explicites, permet au "
  f"système de traiter seul {pct(sel['coverage'], 1)} des cas avec {pct(sel['accuracy_on_auto'])} d'exactitude et de "
  f"signaler les cas ambigus au médecin. Des explications globales et locales rendent les décisions lisibles, et une "
  f"application web rend l'ensemble utilisable.")
P("Le principal enseignement est qu'un outil d'IA médicale se juge autant sur sa capacité à exprimer ses doutes que "
  "sur son exactitude brute.")
H("Suggestions pour des travaux futurs", 2)
bullets(["**Validation externe** sur d'autres jeux de données (autres centres, données récentes) pour mesurer la généralisation.",
         "**Prédiction conforme** (conformal prediction) pour obtenir des garanties statistiques formelles sur le taux d'erreur des décisions automatiques.",
         "**Explications plus fidèles** avec SHAP, et explications contrefactuelles (« quelles mesures auraient changé la décision ? »).",
         "**Traitement des images brutes** par réseaux de neurones convolutifs, avec estimation de l'incertitude (Monte-Carlo dropout, ensembles profonds).",
         "**Évaluation avec des cytopathologistes** pour mesurer le gain réel de temps et de précision en situation de travail.",
         "**Seuils adaptatifs** selon la charge du service ou le profil de risque de la patiente."])

# ================================================================== RÉFÉRENCES
H("Références")
refs = [
    "Agarap, A. F. M. (2018). On breast cancer detection: An application of machine learning algorithms on the Wisconsin diagnostic dataset. In Proceedings of the 2nd International Conference on Machine Learning and Soft Computing (pp. 5–9). ACM.",
    "Akay, M. F. (2009). Support vector machines combined with feature selection for breast cancer diagnosis. Expert Systems with Applications, 36(2), 3240–3247.",
    "Asri, H., Mousannif, H., Al Moatassime, H., & Noel, T. (2016). Using machine learning algorithms for breast cancer risk prediction and diagnosis. Procedia Computer Science, 83, 1064–1069.",
    "Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R. L., Soerjomataram, I., & Jemal, A. (2024). Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA: A Cancer Journal for Clinicians, 74(3), 229–263.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794).",
    "Chow, C. K. (1970). On optimum recognition error and reject tradeoff. IEEE Transactions on Information Theory, 16(1), 41–46.",
    "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297.",
    "Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. In Advances in Neural Information Processing Systems 30 (pp. 4878–4887).",
    "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In Proceedings of the 34th International Conference on Machine Learning (pp. 1321–1330).",
    "Kourou, K., Exarchos, T. P., Exarchos, K. P., Karamouzis, M. V., & Fotiadis, D. I. (2015). Machine learning applications in cancer prognosis and prediction. Computational and Structural Biotechnology Journal, 13, 8–17.",
    "Leibig, C., Allken, V., Ayhan, M. S., Berens, P., & Wahl, S. (2017). Leveraging uncertainty information from deep neural networks for disease detection. Scientific Reports, 7, 17816.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (pp. 4765–4774).",
    "Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. In Proceedings of the 29th AAAI Conference on Artificial Intelligence (pp. 2901–2907).",
    "Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. In Proceedings of the 22nd International Conference on Machine Learning (pp. 625–632).",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In A. Smola et al. (Eds.), Advances in Large Margin Classifiers (pp. 61–74). MIT Press.",
    "Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). \"Why should I trust you?\": Explaining the predictions of any classifier. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 1135–1144).",
    "Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence, 1(5), 206–215.",
    "Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. In IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology (Vol. 1905, pp. 861–870).",
    "Topol, E. J. (2019). High-performance medicine: The convergence of human and artificial intelligence. Nature Medicine, 25(1), 44–56.",
    "Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1994). Machine learning techniques to diagnose breast cancer from image-processed nuclear features of fine needle aspirates. Cancer Letters, 77(2–3), 163–171.",
    "Wolberg, W. H., Mangasarian, O. L., Street, W. N., & Street, N. (1995). Breast Cancer Wisconsin (Diagnostic) [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B",
]
for ref in refs:
    p = doc.add_paragraph(ref); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1); p.paragraph_format.first_line_indent = Cm(-1)
    p.paragraph_format.space_after = Pt(5)
    for r in p.runs: r.font.size = Pt(11)
P("Les références sont présentées selon le style APA (7e édition).", italic=True, size=10)

# ================================================================== ANNEXES
H("Annexes")
H("Annexe A — Extraits de code", 2)


def code(text):
    for line in text.strip("\n").split("\n"):
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1
        r = p.add_run(line if line else " "); r.font.name = "Consolas"; r.font.size = Pt(8.5)
        r._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "F3F5F7")
        p._p.get_or_add_pPr().append(shd)
    doc.add_paragraph()


P("**A.1 Construction de MediTrust (src/train.py)**", align=None)
code('''members = ["Régression logistique", "SVM (RBF)", "Random Forest", "XGBoost", "MLP"]
voting = VotingClassifier([(n, best[n]) for n in members], voting="soft")
meditrust = CalibratedClassifierCV(voting, method="sigmoid", cv=cv5)

# Probabilités hors-plis sur l'entraînement -> choix des seuils sans toucher au test
oof = cross_val_predict(meditrust, X_tr, y_tr, cv=cv10, method="predict_proba")[:, 1]
t_low, t_high = selective_thresholds(y_tr, oof)
meditrust.fit(X_tr, y_tr)''')
P("**A.2 Choix des seuils de la décision sélective**", align=None)
code('''def selective_thresholds(y, p):
    pm, pb = np.sort(p[y == 1]), np.sort(p[y == 0])
    k_m = int(np.floor(0.01 * len(pm)))   # au plus 1 % de malignes sous t_bas
    k_b = int(np.floor(0.01 * len(pb)))   # au plus 1 % de bénignes au-dessus de t_haut
    t_low, t_high = pm[k_m], pb[len(pb) - 1 - k_b]
    return min(t_low, 0.5), max(t_high, 0.5)

def selective_decide(p, t_low, t_high):     # 0 = bénigne, 1 = maligne, -1 = renvoi
    return np.where(p < t_low, 0, np.where(p > t_high, 1, -1))''')
P("**A.3 Explication locale par occlusion (app/app.py)**", align=None)
code('''Xo = pd.DataFrame(np.repeat(x.values, len(FEATS), 0), columns=FEATS)
for i, f in enumerate(FEATS):
    Xo.iloc[i, i] = MED[f]                  # remplace la variable i par sa médiane
contrib = p - MODEL.predict_proba(Xo)[:, 1]  # variation de P(maligne)''')
H("Annexe B — Reproduire le projet", 2)
code('''pip install -r requirements.txt
python src/eda.py              # analyse exploratoire  -> figures/01..05
python src/train.py            # modèles + MediTrust   -> figures/06..12, models/, results/
python app/app.py              # application web       -> http://127.0.0.1:5000
python report/build_report.py  # régénère ce rapport''')
H("Annexe C — Statistiques descriptives (extrait)", 2)
ds = pd.read_csv(RES / "descriptive_stats.csv", index_col=0).loc[[c for c in imp.feature if True][:10]]
table(["Variable", "Moyenne", "Écart-type", "Min", "Médiane", "Max"],
      [[i, num(r["mean"]), num(r["std"]), num(r["min"]), num(r["50%"]), num(r["max"])] for i, r in ds.iterrows()],
      "Statistiques descriptives des 10 variables les plus importantes", widths=[4.5, 2.2, 2.2, 2.2, 2.2, 2.2], size=9)

# ------------------------------------------------------------------ pied de page avec numéro
for s in doc.sections:
    s.different_first_page_header_footer = True
    fp = s.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(fp, " PAGE ", "1")

doc.save(OUT)
print("Rapport écrit :", OUT)
