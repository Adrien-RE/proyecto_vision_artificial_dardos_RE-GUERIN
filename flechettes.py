"""
flechettes.py · Code commun du projet fléchettes (Adrien RE · Thomas GUERIN)
Visión Artificial y Reconocimiento de Patrones

Toutes les fonctions partagées entre les notebooks : géométrie de la cible,
module de score, données DeepDarts, partition, patchs, métriques et résultats.
Règle d'équipe : on importe ce fichier, on ne recopie pas ses fonctions.
Si on modifie une fonction, on prévient l'autre.

Utilisation dans Google Colab (à mettre dans la première cellule) :

    from google.colab import drive
    drive.mount('/content/drive')
    import sys
    sys.path.append('/content/drive/MyDrive/deepdarts')   # dossier qui contient ce fichier
    import flechettes as fl

    fl.fixer_graine()
    fl.preparer_donnees()                    # décompresse les zip dans /content/deepdarts
    df = fl.charger_labels()                 # labels.pkl + colonnes dataset, n_fleches, split
    fl.verifier_partition(df)                # affiche et contrôle les effectifs

Si vous modifiez ce fichier pendant une session Colab, rechargez-le avec :
    import importlib; importlib.reload(fl)
"""

import os
import random
import zipfile

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0 · Constantes du projet
# ---------------------------------------------------------------------------

SEED = 0

DRIVE_DIR = '/content/drive/MyDrive/deepdarts'   # zip, partitions.csv, resultats/
DATA_DIR = '/content/deepdarts'                  # données décompressées (disque Colab)
TAILLE_IMAGE = 800                               # images cropped_images/800

NOMS_CLASSES = ['fond', 'calibration', 'pointe']  # classes des patchs


def fixer_graine(seed=SEED):
    """Fixe la graine de random, numpy et torch (si installé)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 1 · Géométrie de la cible (repère en mm, centré sur le bull,
#     x vers la droite, y vers le bas)
# ---------------------------------------------------------------------------

R_DOUBLE_OUT = 170.0
R_DOUBLE_IN = 160.0
R_TRIPLE_OUT = 107.4
R_TRIPLE_IN = 97.4
R_BULL = 15.9
R_BULLSEYE = 6.35
RAYONS_FILS = [R_DOUBLE_OUT, R_DOUBLE_IN, R_TRIPLE_OUT, R_TRIPLE_IN, R_BULL, R_BULLSEYE]

# Secteurs dans le sens horaire en partant du haut
SECTEURS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

# Points de calibration DeepDarts : 0 = 5/20 (haut), 1 = 17/3 (bas),
# 2 = 8/11 (gauche), 3 = 13/6 (droite), sur le bord extérieur du double
CAL_ANGLES = [-9, 171, 261, 81]


def point_cible(r, theta_deg):
    """Point (mm) à la distance r du centre, angle mesuré dans le sens horaire depuis le haut."""
    t = np.deg2rad(theta_deg)
    return np.array([r * np.sin(t), -r * np.cos(t)])


CAL_MM = np.array([point_cible(R_DOUBLE_OUT, a) for a in CAL_ANGLES], dtype=np.float32)


def score_fleche(p_mm):
    """Score d'une fléchette à partir de sa position (x, y) en mm. Renvoie (texte, points)."""
    x, y = p_mm
    r = np.hypot(x, y)
    if r <= R_BULLSEYE:
        return 'DB', 50
    if r <= R_BULL:
        return 'B', 25
    if r > R_DOUBLE_OUT:
        return '0', 0
    theta = np.degrees(np.arctan2(x, -y)) % 360
    secteur = SECTEURS[int(((theta + 9) % 360) // 18)]
    if r > R_DOUBLE_IN:
        return f'D{secteur}', 2 * secteur
    if R_TRIPLE_IN < r <= R_TRIPLE_OUT:
        return f'T{secteur}', 3 * secteur
    return str(secteur), secteur


def appliquer(H, pts):
    """Applique une homographie 3x3 à des points (N, 2)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def homographie(cal_px):
    """Homographie image -> cible (mm) à partir des 4 points de calibration (pixels).
    Renvoie None si un point manque (NaN ou coordonnée <= 0)."""
    cal_px = np.asarray(cal_px, np.float64)[:, :2]
    if cal_px.shape[0] != 4 or not np.isfinite(cal_px).all() or (cal_px <= 0).any():
        return None
    H, _ = cv2.findHomography(cal_px.astype(np.float32), CAL_MM)
    return H


def scores_volee(cal_px, pointes_px):
    """LE module de score commun. Entrée : 4 points de calibration et les pointes,
    en pixels de la même image. Sortie : liste de (texte, points), ou None si
    la calibration est inutilisable."""
    H = homographie(cal_px)
    if H is None:
        return None
    return [score_fleche(p) for p in appliquer(H, pointes_px)]


def score_total(cal_px, pointes_px):
    """Score total d'une volée (0 si aucune pointe, None si calibration inutilisable)."""
    s = scores_volee(cal_px, pointes_px)
    return None if s is None else sum(p for _, p in s)


def nos_scores(xy):
    """Compatibilité avec le notebook 01 : xy normalisés (4 calibrations + pointes)."""
    xy = np.asarray(xy, np.float64)[:, :2]
    if len(xy) <= 4:
        return []
    s = scores_volee(xy[:4], xy[4:])
    return [] if s is None else [p for _, p in s]


BOARD_DICT = {0: '13', 1: '4', 2: '18', 3: '1', 4: '20', 5: '5', 6: '12', 7: '9', 8: '14', 9: '11',
              10: '8', 11: '16', 12: '7', 13: '19', 14: '3', 15: '17', 16: '2', 17: '15', 18: '10', 19: '6'}


def scores_auteurs(xy):
    """Recodage de get_dart_scores (DeepDarts), pour contrôle. xy normalisés."""
    xy = np.asarray(xy, np.float64)[:, :2].copy()
    if len(xy) <= 4 or (xy[:4] <= 0).any():
        return []
    c = xy[:4].mean(0)
    r = np.linalg.norm(xy[:4] - c, axis=1).mean()
    dst = np.float32([[c[0], c[1] - r], [c[0], c[1] + r], [c[0] - r, c[1]], [c[0] + r, c[1]]])
    M = cv2.getPerspectiveTransform(xy[:4].astype(np.float32), dst)
    xy = appliquer(M, xy)
    c = xy[:4].mean(0)
    r_d = np.linalg.norm(xy[:4] - c, axis=1).mean()
    k = r_d / 0.170
    r_t, r_ob, r_ib, w = 0.1074 * k, 0.0159 * k, 0.00635 * k, 0.01 * k
    out = []
    for dx, dy in xy[4:] - c:
        a = np.degrees(np.arctan2(-dy, dx)) % 360
        d = np.hypot(dx, dy)
        if d > r_d:
            out.append(0)
        elif d <= r_ib:
            out.append(50)
        elif d <= r_ob:
            out.append(25)
        else:
            n = int(BOARD_DICT[int(a / 18)])
            out.append(2 * n if d > r_d - w else 3 * n if r_t - w < d <= r_t else n)
    return out


def dessiner_cible(taille=800, marge=1.15, remplie=True):
    """Image RGB d'une cible vue de face + matrice S (mm -> pixels)."""
    s = taille / (2 * R_DOUBLE_OUT * marge)
    S = np.array([[s, 0, taille / 2], [0, s, taille / 2], [0, 0, 1]], dtype=np.float64)
    img = np.full((taille, taille, 3), 30, np.uint8)
    c = (taille // 2, taille // 2)
    noir, blanc, rouge, vert = (20, 20, 20), (235, 225, 200), (200, 30, 30), (30, 150, 60)
    if remplie:
        for k in range(20):
            e0, e1 = -9 + 18 * k - 90, 9 + 18 * k - 90
            base = noir if k % 2 == 0 else blanc
            anneau = rouge if k % 2 == 0 else vert
            for r_ext, col in [(R_DOUBLE_OUT, anneau), (R_DOUBLE_IN, base),
                               (R_TRIPLE_OUT, anneau), (R_TRIPLE_IN, base)]:
                cv2.ellipse(img, c, (int(r_ext * s),) * 2, 0, e0, e1, col, -1)
        cv2.circle(img, c, int(R_BULL * s), vert, -1)
        cv2.circle(img, c, int(R_BULLSEYE * s), rouge, -1)
    for r in RAYONS_FILS:
        cv2.circle(img, c, int(r * s), (200, 200, 200), 1, cv2.LINE_AA)
    for k in range(20):
        p0 = S @ np.r_[point_cible(R_BULL, -9 + 18 * k), 1]
        p1 = S @ np.r_[point_cible(R_DOUBLE_OUT, -9 + 18 * k), 1]
        cv2.line(img, tuple(int(v) for v in p0[:2]), tuple(int(v) for v in p1[:2]),
                 (200, 200, 200), 1, cv2.LINE_AA)
    for k, n in enumerate(SECTEURS):
        p = S @ np.r_[point_cible(R_DOUBLE_OUT * 1.08, 18 * k), 1]
        cv2.putText(img, str(n), (int(p[0]) - 10, int(p[1]) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img, S


# ---------------------------------------------------------------------------
# 2 · Données DeepDarts et partition
# ---------------------------------------------------------------------------

# Sessions de validation et de test des auteurs (dataloader.py). Le reste = train.
SPLITS = {
    'd1': {'val': ['d1_02_06_2020', 'd1_02_16_2020', 'd1_02_22_2020'],
           'test': ['d1_03_03_2020', 'd1_03_19_2020', 'd1_03_23_2020', 'd1_03_27_2020',
                    'd1_03_28_2020', 'd1_03_30_2020', 'd1_03_31_2020']},
    'd2': {'val': ['d2_02_03_2021', 'd2_02_05_2021'],
           'test': ['d2_03_03_2020', 'd2_02_10_2021', 'd2_02_03_2021_2']},
}

# Effectifs attendus (images) : contrôle obligatoire au début de chaque notebook
EFFECTIFS_ATTENDUS = {('d1', 'train'): 12000, ('d1', 'val'): 1000, ('d1', 'test'): 2000,
                      ('d2', 'train'): 830, ('d2', 'val'): 70, ('d2', 'test'): 150}


def _trouver(nom, racine):
    for d, _, fichiers in os.walk(racine):
        if nom in fichiers:
            return os.path.join(d, nom)
        if os.path.basename(d) == nom:
            return d
    return None


def preparer_donnees(drive_dir=DRIVE_DIR, data_dir=DATA_DIR):
    """Décompresse labels_pkl.zip et cropped_images.zip du Drive vers le disque Colab
    (une seule fois par session). Renvoie (chemin de labels.pkl, dossier des images 800)."""
    os.makedirs(data_dir, exist_ok=True)
    for nom_zip, cible in [('labels_pkl.zip', 'labels.pkl'), ('cropped_images.zip', '800')]:
        if _trouver(cible, data_dir) is None:
            src = os.path.join(drive_dir, nom_zip)
            if not os.path.exists(src):
                raise FileNotFoundError(f'Introuvable : {src}')
            print('Décompression de', nom_zip, '...')
            with zipfile.ZipFile(src) as z:
                z.extractall(data_dir)
    labels, img_dir = _trouver('labels.pkl', data_dir), _trouver('800', data_dir)
    print('labels :', labels, '\nimages :', img_dir)
    return labels, img_dir


def dossier_images(data_dir=DATA_DIR):
    return _trouver('800', data_dir)


def partition_de(img_folder):
    """Partition ('train', 'val' ou 'test') d'une session."""
    s = SPLITS[img_folder[:2]]
    if img_folder in s['val']:
        return 'val'
    if img_folder in s['test']:
        return 'test'
    return 'train'


def charger_labels(chemin=None, partitions_csv=None, data_dir=DATA_DIR):
    """Charge labels.pkl et ajoute les colonnes dataset ('d1'/'d2'), n_fleches et split.
    Si partitions_csv est donné, la partition est lue dans ce fichier (et comparée à SPLITS)."""
    chemin = chemin or _trouver('labels.pkl', data_dir)
    df = pd.read_pickle(chemin).reset_index(drop=True)
    df['xy'] = df['xy'].apply(lambda a: np.asarray(a, np.float64)[:, :2])
    df['dataset'] = df['img_folder'].str[:2]
    df['n_fleches'] = df['xy'].apply(lambda a: max(len(a) - 4, 0))
    df['split'] = df['img_folder'].apply(partition_de)
    if partitions_csv is not None:
        p = pd.read_csv(partitions_csv)
        m = df.merge(p[['img_folder', 'img_name', 'split']], on=['img_folder', 'img_name'],
                     how='left', suffixes=('', '_csv'))
        if m['split_csv'].isna().any() or (m['split_csv'] != m['split']).any():
            raise ValueError('partitions.csv ne correspond pas à SPLITS : ne pas continuer, en parler !')
    return df


def verifier_partition(df):
    """Affiche les effectifs par sous-ensemble et partition, et vérifie qu'ils sont ceux attendus
    et qu'aucune session n'est dans deux partitions."""
    tab = pd.crosstab(df['dataset'], df['split'])
    print(tab)
    assert (df.groupby('img_folder')['split'].nunique() == 1).all(), 'Fuite : session dans 2 partitions'
    for (d, s), n in EFFECTIFS_ATTENDUS.items():
        vu = int(tab.loc[d, s]) if d in tab.index and s in tab.columns else 0
        assert vu == n, f'Effectif inattendu pour {d}/{s} : {vu} au lieu de {n}'
    print('Partition conforme ✔')


def sous_echantillon(df, n, seed=SEED):
    """Tire n images (par ex. dans le train) de façon reproductible."""
    return df.sample(min(n, len(df)), random_state=seed)


def charger_image(ligne, img_dir=None, gris=False):
    """Image d'une ligne de labels, en RGB uint8 (ou en gris float 0-1 si gris=True)."""
    img_dir = img_dir or dossier_images()
    img = cv2.imread(os.path.join(img_dir, ligne['img_folder'], ligne['img_name']))
    if img is None:
        raise FileNotFoundError(f"Image illisible : {ligne['img_folder']}/{ligne['img_name']}")
    if gris:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # OpenCV lit en BGR


def points_px(ligne, largeur=TAILLE_IMAGE, hauteur=TAILLE_IMAGE):
    """(calibration (4, 2), pointes (N, 2)) en pixels."""
    xy = np.asarray(ligne['xy'], np.float64)[:, :2] * [largeur, hauteur]
    return xy[:4], xy[4:]


# ---------------------------------------------------------------------------
# 3 · Patchs (classification fond / calibration / pointe)
# ---------------------------------------------------------------------------

def recorter(img, x, y, taille=32):
    """Patch taille x taille centré en (x, y). Bord complété par des zéros."""
    m = taille // 2
    pad = np.pad(img, m) if img.ndim == 2 else np.pad(img, ((m, m), (m, m), (0, 0)))
    return _couper(pad, x, y, taille)


def _couper(img_pad, x, y, taille):
    """Patch découpé dans une image déjà complétée de taille//2 pixels de chaque côté.
    .copy() est indispensable : sans lui, le patch garde toute l'image en mémoire."""
    x, y = int(round(x)), int(round(y))
    return img_pad[y:y + taille, x:x + taille].copy()


def _positions_difficiles(H_inv, n, gen):
    """Positions (pixels) prises SUR la cible : moitié sur les fils (anneaux et lignes de secteurs),
    moitié au hasard dans le disque de rayon 200 mm (ce qui inclut les numéros)."""
    pts = []
    for i in range(n):
        if i % 2 == 0:
            if gen.random() < 0.5:   # sur un anneau
                r, a = gen.choice(RAYONS_FILS[:4]) + gen.normal(0, 1), gen.uniform(0, 360)
            else:                    # sur une ligne de secteur
                r, a = gen.uniform(R_BULL, R_DOUBLE_OUT), -9 + 18 * gen.integers(20) + gen.normal(0, 0.5)
        else:
            r, a = 200 * np.sqrt(gen.random()), gen.uniform(0, 360)
        pts.append(point_cible(r, a))
    return appliquer(H_inv, np.array(pts))


def extraire_patchs(df, img_dir=None, taille=32, n_fond=10, n_difficiles=0,
                    dist_min=None, seed=SEED):
    """Patchs en gris (0-1) des images de df.
    Par image : les 4 calibrations (classe 1), les pointes (classe 2),
    n_fond patchs de fond au hasard dans l'image (classe 0) et n_difficiles patchs
    de fond pris sur la cible (fils, numéros) (classe 0 aussi).
    Un fond est gardé seulement s'il est à plus de dist_min pixels de tout point annoté.
    Renvoie X (N, taille*taille) float32, y (N,), origine (N,) = index de l'image dans df,
    difficile (N,) = True pour les fonds difficiles."""
    gen = np.random.default_rng(seed)
    dist_min = taille if dist_min is None else dist_min
    X, y, origine, difficile = [], [], [], []
    for idx, ligne in df.iterrows():
        img = charger_image(ligne, img_dir, gris=True)
        h, w = img.shape
        img_pad = np.pad(img, taille // 2)            # marge ajoutée une seule fois par image
        pts = np.clip(np.asarray(ligne['xy'])[:, :2] * [w, h], 0, [w - 1, h - 1])
        for i, (px, py) in enumerate(pts):
            X.append(_couper(img_pad, px, py, taille)); y.append(1 if i < 4 else 2)
            origine.append(idx); difficile.append(False)

        def ajouter_fond(candidats, est_difficile, n_voulu):
            k = 0
            for cx, cy in candidats:
                if k == n_voulu:
                    break
                if 0 <= cx < w and 0 <= cy < h and np.hypot(*(pts - [cx, cy]).T).min() > dist_min:
                    X.append(_couper(img_pad, cx, cy, taille)); y.append(0)
                    origine.append(idx); difficile.append(est_difficile)
                    k += 1

        ajouter_fond(gen.uniform(0, [w, h], (50 * n_fond + 10, 2)), False, n_fond)
        if n_difficiles > 0:
            H = homographie(pts[:4])
            if H is not None:
                cand = _positions_difficiles(np.linalg.inv(H), 20 * n_difficiles, gen)
                ajouter_fond(cand, True, n_difficiles)

    X = np.stack(X).reshape(len(X), -1).astype(np.float32)
    return X, np.array(y, np.int64), np.array(origine), np.array(difficile)


# ---------------------------------------------------------------------------
# 4 · Métriques
# ---------------------------------------------------------------------------

def matrice_confusion(y_vrai, y_pred, n_classes=3):
    """Lignes : ce que c'était ; colonnes : ce que le modèle a dit."""
    M = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(M, (np.asarray(y_vrai), np.asarray(y_pred)), 1)
    return M


def metriques_classe(y_vrai, y_pred, classe):
    """Précision, rappel (exhaustividad) et F1 d'une classe contre les autres."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    vp = int(((y_pred == classe) & (y_vrai == classe)).sum())
    fp = int(((y_pred == classe) & (y_vrai != classe)).sum())
    fn = int(((y_pred != classe) & (y_vrai == classe)).sum())
    p = vp / (vp + fp) if vp + fp else 0.0
    r = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'précision': p, 'rappel': r, 'F1': f1, 'VP': vp, 'FP': fp, 'FN': fn}


def rapport(y_vrai, y_pred, nom='', noms=NOMS_CLASSES):
    """Affiche exactitude, métriques par classe, F1 macro et matrice de confusion.
    Renvoie un dict (pratique pour construire un tableau comparatif)."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    res = {'modèle': nom, 'exactitude': float((y_vrai == y_pred).mean())}
    print(f'--- {nom} ---  exactitude {res["exactitude"]:.1%}')
    f1s = []
    for c, n in enumerate(noms):
        m = metriques_classe(y_vrai, y_pred, c)
        f1s.append(m['F1'])
        res[f'F1 {n}'] = m['F1']
        print(f"   {n:>12s}: précision {m['précision']:6.1%} · rappel {m['rappel']:6.1%} · F1 {m['F1']:.2f}")
    res['F1 macro'] = float(np.mean(f1s))
    print(f"   F1 macro : {res['F1 macro']:.2f}")
    M = matrice_confusion(y_vrai, y_pred, len(noms))
    print('   Matrice de confusion (lignes : vrai, colonnes : prédit)')
    print('   ' + ' ' * 12 + ''.join(f'{n:>13s}' for n in noms))
    for c, n in enumerate(noms):
        print('   ' + f'{n:>12s}' + ''.join(f'{v:13d}' for v in M[c]))
    return res


def apparier_points(pred, vrai, seuil=5.0):
    """Appariement glouton (le plus proche d'abord) entre points prédits et vrais, en pixels.
    Un prédit est correct s'il est à moins de `seuil` px d'un vrai encore libre.
    Renvoie (VP, FP, FN, distances des VP)."""
    pred, vrai = np.asarray(pred, float).reshape(-1, 2), np.asarray(vrai, float).reshape(-1, 2)
    if len(pred) == 0 or len(vrai) == 0:
        return 0, len(pred), len(vrai), []
    D = np.linalg.norm(pred[:, None] - vrai[None], axis=2)
    libres_p, libres_v, dists = set(range(len(pred))), set(range(len(vrai))), []
    for i, j in zip(*np.unravel_index(np.argsort(D, axis=None), D.shape)):
        if D[i, j] > seuil:
            break
        if i in libres_p and j in libres_v:
            libres_p.remove(i); libres_v.remove(j); dists.append(float(D[i, j]))
    return len(dists), len(libres_p), len(libres_v), dists


def pcs(scores_vrais, scores_predits):
    """Percent Correct Score : % d'images dont le score total prédit est exact
    (une prédiction None, calibration ratée, compte comme fausse)."""
    v = list(scores_vrais); p = list(scores_predits)
    return float(np.mean([pp is not None and pp == vv for vv, pp in zip(v, p)]))


# ---------------------------------------------------------------------------
# 5 · Fichiers de résultats communs (resultats/<approche>_<val|test>.csv)
# ---------------------------------------------------------------------------

COLONNES_RESULTATS = ['img_folder', 'img_name', 'dataset', 'score_vrai', 'score_predit',
                      'n_pointes_vraies', 'n_pointes_predites', 'calibration']


def ecrire_resultats(lignes, approche, partition, drive_dir=DRIVE_DIR):
    """lignes : liste de dicts avec les clés de COLONNES_RESULTATS
    (calibration = 'annotee' ou 'predite'). Écrit resultats/<approche>_<partition>.csv."""
    assert partition in ('val', 'test')
    res = pd.DataFrame(lignes)
    manquantes = set(COLONNES_RESULTATS) - set(res.columns)
    assert not manquantes, f'Colonnes manquantes : {manquantes}'
    dossier = os.path.join(drive_dir, 'resultats')
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, f'{approche}_{partition}.csv')
    res[COLONNES_RESULTATS].to_csv(chemin, index=False)
    for (d, c), g in res.groupby(['dataset', 'calibration']):
        print(f'{approche} · {partition} · {d} · calibration {c} : PCS {pcs(g.score_vrai, g.score_predit):.1%}'
              f' sur {len(g)} images')
    print('Écrit :', chemin)
    return chemin
