"""
flechettes.py · Código común del proyecto de dardos (Adrien RE · Thomas GUERIN)
Visión Artificial y Reconocimiento de Patrones

Todas las funciones compartidas entre los cuadernos: geometría de la diana,
módulo de puntuación, datos DeepDarts, partición, parches, métricas y resultados.
Regla del equipo: se importa este fichero, no se copian sus funciones.
Si se modifica una función, se avisa al otro.
(Los nombres de funciones y variables se quedaron en francés, el idioma de trabajo
del equipo; cambiarlos rompería los cuadernos ya ejecutados.)

Uso en Google Colab (en la primera celda):

    from google.colab import drive
    drive.mount('/content/drive')
    import sys
    sys.path.append('/content/drive/MyDrive/deepdarts')   # carpeta que contiene este fichero
    import flechettes as fl

    fl.fixer_graine()
    fl.preparer_donnees()                    # descomprime los zip en /content/deepdarts
    df = fl.charger_labels()                 # labels.pkl + columnas dataset, n_fleches, split
    fl.verifier_partition(df)                # muestra y comprueba los tamaños

Si se modifica este fichero durante una sesión de Colab, se recarga con:
    import importlib; importlib.reload(fl)
"""

import os
import random
import zipfile

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0 · Constantes del proyecto
# ---------------------------------------------------------------------------

SEED = 0

DRIVE_DIR = '/content/drive/MyDrive/deepdarts'   # zip, partitions.csv, resultats/
DATA_DIR = '/content/deepdarts'                  # datos descomprimidos (disco de Colab)
TAILLE_IMAGE = 800                               # images cropped_images/800

NOMS_CLASSES = ['fond', 'calibration', 'pointe']  # clases de los parches (fondo, calibración, punta)


def fixer_graine(seed=SEED):
    """Fija la semilla de random, numpy y torch (si está instalado)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 1 · Geometría de la diana (sistema en mm, centrado en el bull,
#     x hacia la derecha, y hacia abajo)
# ---------------------------------------------------------------------------

R_DOUBLE_OUT = 170.0
R_DOUBLE_IN = 160.0
R_TRIPLE_OUT = 107.4
R_TRIPLE_IN = 97.4
R_BULL = 15.9
R_BULLSEYE = 6.35
RAYONS_FILS = [R_DOUBLE_OUT, R_DOUBLE_IN, R_TRIPLE_OUT, R_TRIPLE_IN, R_BULL, R_BULLSEYE]

# Sectores en sentido horario empezando por arriba
SECTEURS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

# Puntos de calibración DeepDarts: 0 = 5/20 (arriba), 1 = 17/3 (abajo),
# 2 = 8/11 (izquierda), 3 = 13/6 (derecha), en el borde exterior del doble
CAL_ANGLES = [-9, 171, 261, 81]


def point_cible(r, theta_deg):
    """Punto (mm) a distancia r del centro, ángulo medido en sentido horario desde arriba."""
    t = np.deg2rad(theta_deg)
    return np.array([r * np.sin(t), -r * np.cos(t)])


CAL_MM = np.array([point_cible(R_DOUBLE_OUT, a) for a in CAL_ANGLES], dtype=np.float32)


def score_fleche(p_mm):
    """Puntuación de un dardo a partir de su posición (x, y) en mm. Devuelve (texto, puntos)."""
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
    """Aplica una homografía 3x3 a puntos (N, 2)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def homographie(cal_px):
    """Homografía imagen -> diana (mm) a partir de los 4 puntos de calibración (píxeles).
    Devuelve None si falta un punto (NaN o coordenada <= 0)."""
    cal_px = np.asarray(cal_px, np.float64)[:, :2]
    if cal_px.shape[0] != 4 or not np.isfinite(cal_px).all() or (cal_px <= 0).any():
        return None
    H, _ = cv2.findHomography(cal_px.astype(np.float32), CAL_MM)
    return H


def scores_volee(cal_px, pointes_px):
    """EL módulo de puntuación común. Entrada: 4 puntos de calibración y las puntas,
    en píxeles de la misma imagen. Salida: lista de (texto, puntos), o None si
    la calibración no se puede usar."""
    H = homographie(cal_px)
    if H is None:
        return None
    return [score_fleche(p) for p in appliquer(H, pointes_px)]


def score_total(cal_px, pointes_px):
    """Puntuación total de una tirada (0 si no hay puntas, None si la calibración no se puede usar)."""
    s = scores_volee(cal_px, pointes_px)
    return None if s is None else sum(p for _, p in s)


def nos_scores(xy):
    """Compatibilidad con el cuaderno 01: xy normalizados (4 calibraciones + puntas)."""
    xy = np.asarray(xy, np.float64)[:, :2]
    if len(xy) <= 4:
        return []
    s = scores_volee(xy[:4], xy[4:])
    return [] if s is None else [p for _, p in s]


BOARD_DICT = {0: '13', 1: '4', 2: '18', 3: '1', 4: '20', 5: '5', 6: '12', 7: '9', 8: '14', 9: '11',
              10: '8', 11: '16', 12: '7', 13: '19', 14: '3', 15: '17', 16: '2', 17: '15', 18: '10', 19: '6'}


def scores_auteurs(xy):
    """Recodificación de get_dart_scores (DeepDarts), como control. xy normalizados."""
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
    """Imagen RGB de una diana vista de frente + matriz S (mm -> píxeles)."""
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
# 2 · Datos DeepDarts y partición
# ---------------------------------------------------------------------------

# Sesiones de validación y de test de los autores (dataloader.py). El resto = train.
SPLITS = {
    'd1': {'val': ['d1_02_06_2020', 'd1_02_16_2020', 'd1_02_22_2020'],
           'test': ['d1_03_03_2020', 'd1_03_19_2020', 'd1_03_23_2020', 'd1_03_27_2020',
                    'd1_03_28_2020', 'd1_03_30_2020', 'd1_03_31_2020']},
    'd2': {'val': ['d2_02_03_2021', 'd2_02_05_2021'],
           'test': ['d2_03_03_2020', 'd2_02_10_2021', 'd2_02_03_2021_2']},
}

# Tamaños esperados (imágenes): control obligatorio al principio de cada cuaderno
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
    """Descomprime labels_pkl.zip y cropped_images.zip de Drive al disco de Colab
    (una sola vez por sesión). Devuelve (ruta de labels.pkl, carpeta de las imágenes 800)."""
    os.makedirs(data_dir, exist_ok=True)
    for nom_zip, cible in [('labels_pkl.zip', 'labels.pkl'), ('cropped_images.zip', '800')]:
        if _trouver(cible, data_dir) is None:
            src = os.path.join(drive_dir, nom_zip)
            if not os.path.exists(src):
                raise FileNotFoundError(f'No encontrado: {src}')
            print('Descomprimiendo', nom_zip, '...')
            with zipfile.ZipFile(src) as z:
                z.extractall(data_dir)
    labels, img_dir = _trouver('labels.pkl', data_dir), _trouver('800', data_dir)
    print('labels :', labels, '\nimages :', img_dir)
    return labels, img_dir


def dossier_images(data_dir=DATA_DIR):
    return _trouver('800', data_dir)


def partition_de(img_folder):
    """Partición ('train', 'val' o 'test') de una sesión."""
    s = SPLITS[img_folder[:2]]
    if img_folder in s['val']:
        return 'val'
    if img_folder in s['test']:
        return 'test'
    return 'train'


def charger_labels(chemin=None, partitions_csv=None, data_dir=DATA_DIR):
    """Carga labels.pkl y añade las columnas dataset ('d1'/'d2'), n_fleches y split.
    Si se da partitions_csv, la partición se lee de ese fichero (y se compara con SPLITS)."""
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
            raise ValueError('partitions.csv no coincide con SPLITS: no seguir y comentarlo')
    return df


def verifier_partition(df):
    """Muestra los tamaños por subconjunto y partición, comprueba que son los esperados
    y que ninguna sesión está en dos particiones."""
    tab = pd.crosstab(df['dataset'], df['split'])
    print(tab)
    assert (df.groupby('img_folder')['split'].nunique() == 1).all(), 'Fuga: sesión en 2 particiones'
    for (d, s), n in EFFECTIFS_ATTENDUS.items():
        vu = int(tab.loc[d, s]) if d in tab.index and s in tab.columns else 0
        assert vu == n, f'Tamaño inesperado para {d}/{s}: {vu} en lugar de {n}'
    print('Partición correcta ✔')


def sous_echantillon(df, n, seed=SEED):
    """Toma n imágenes (por ejemplo del train) de forma reproducible."""
    return df.sample(min(n, len(df)), random_state=seed)


def charger_image(ligne, img_dir=None, gris=False):
    """Imagen de una fila de labels, en RGB uint8 (o en gris float 0-1 si gris=True)."""
    img_dir = img_dir or dossier_images()
    img = cv2.imread(os.path.join(img_dir, ligne['img_folder'], ligne['img_name']))
    if img is None:
        raise FileNotFoundError(f"Imagen ilegible: {ligne['img_folder']}/{ligne['img_name']}")
    if gris:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # OpenCV lee en BGR


def points_px(ligne, largeur=TAILLE_IMAGE, hauteur=TAILLE_IMAGE):
    """(calibración (4, 2), puntas (N, 2)) en píxeles."""
    xy = np.asarray(ligne['xy'], np.float64)[:, :2] * [largeur, hauteur]
    return xy[:4], xy[4:]


# ---------------------------------------------------------------------------
# 3 · Parches (clasificación fondo / calibración / punta)
# ---------------------------------------------------------------------------

def recorter(img, x, y, taille=32):
    """Parche taille x taille centrado en (x, y). Borde rellenado con ceros."""
    m = taille // 2
    pad = np.pad(img, m) if img.ndim == 2 else np.pad(img, ((m, m), (m, m), (0, 0)))
    return _couper(pad, x, y, taille)


def _couper(img_pad, x, y, taille):
    """Parche recortado de una imagen ya rellenada con taille//2 píxeles por cada lado.
    .copy() es imprescindible: sin él, el parche mantiene toda la imagen en memoria."""
    x, y = int(round(x)), int(round(y))
    return img_pad[y:y + taille, x:x + taille].copy()


def _positions_difficiles(H_inv, n, gen):
    """Posiciones (píxeles) tomadas SOBRE la diana: la mitad en los alambres (anillos y líneas de sectores),
    la otra mitad al azar en el disco de radio 200 mm (que incluye los números)."""
    pts = []
    for i in range(n):
        if i % 2 == 0:
            if gen.random() < 0.5:   # sobre un anillo
                r, a = gen.choice(RAYONS_FILS[:4]) + gen.normal(0, 1), gen.uniform(0, 360)
            else:                    # sobre una línea de sector
                r, a = gen.uniform(R_BULL, R_DOUBLE_OUT), -9 + 18 * gen.integers(20) + gen.normal(0, 0.5)
        else:
            r, a = 200 * np.sqrt(gen.random()), gen.uniform(0, 360)
        pts.append(point_cible(r, a))
    return appliquer(H_inv, np.array(pts))


def extraire_patchs(df, img_dir=None, taille=32, n_fond=10, n_difficiles=0,
                    dist_min=None, seed=SEED):
    """Parches en gris (0-1) de las imágenes de df.
    Por imagen: las 4 calibraciones (clase 1), las puntas (clase 2),
    n_fond parches de fondo al azar en la imagen (clase 0) y n_difficiles parches
    de fondo tomados sobre la diana (alambres, números) (también clase 0).
    Un fondo solo se guarda si está a más de dist_min píxeles de todo punto anotado.
    Devuelve X (N, taille*taille) float32, y (N,), origine (N,) = índice de la imagen en df,
    difficile (N,) = True para los fondos difíciles."""
    gen = np.random.default_rng(seed)
    dist_min = taille if dist_min is None else dist_min
    X, y, origine, difficile = [], [], [], []
    for idx, ligne in df.iterrows():
        img = charger_image(ligne, img_dir, gris=True)
        h, w = img.shape
        img_pad = np.pad(img, taille // 2)            # margen añadido una sola vez por imagen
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
# 4 · Métricas
# ---------------------------------------------------------------------------

def matrice_confusion(y_vrai, y_pred, n_classes=3):
    """Filas: lo que era; columnas: lo que dijo el modelo."""
    M = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(M, (np.asarray(y_vrai), np.asarray(y_pred)), 1)
    return M


def metriques_classe(y_vrai, y_pred, classe):
    """Precisión, exhaustividad (recall) y F1 de una clase frente a las demás.
    (Las claves del diccionario se quedan en francés para no romper los cuadernos.)"""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    vp = int(((y_pred == classe) & (y_vrai == classe)).sum())
    fp = int(((y_pred == classe) & (y_vrai != classe)).sum())
    fn = int(((y_pred != classe) & (y_vrai == classe)).sum())
    p = vp / (vp + fp) if vp + fp else 0.0
    r = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'précision': p, 'rappel': r, 'F1': f1, 'VP': vp, 'FP': fp, 'FN': fn}


def rapport(y_vrai, y_pred, nom='', noms=NOMS_CLASSES):
    """Muestra exactitud, métricas por clase, F1 macro y matriz de confusión.
    Devuelve un dict (práctico para construir una tabla comparativa)."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    res = {'modèle': nom, 'exactitude': float((y_vrai == y_pred).mean())}
    print(f'--- {nom} ---  exactitud {res["exactitude"]:.1%}')
    f1s = []
    for c, n in enumerate(noms):
        m = metriques_classe(y_vrai, y_pred, c)
        f1s.append(m['F1'])
        res[f'F1 {n}'] = m['F1']
        print(f"   {n:>12s}: precisión {m['précision']:6.1%} · exhaustividad {m['rappel']:6.1%} · F1 {m['F1']:.2f}")
    res['F1 macro'] = float(np.mean(f1s))
    print(f"   F1 macro: {res['F1 macro']:.2f}")
    M = matrice_confusion(y_vrai, y_pred, len(noms))
    print('   Matriz de confusión (filas: verdadero, columnas: predicho)')
    print('   ' + ' ' * 12 + ''.join(f'{n:>13s}' for n in noms))
    for c, n in enumerate(noms):
        print('   ' + f'{n:>12s}' + ''.join(f'{v:13d}' for v in M[c]))
    return res


def apparier_points(pred, vrai, seuil=5.0):
    """Emparejamiento voraz (el más cercano primero) entre puntos predichos y verdaderos, en píxeles.
    Un predicho es correcto si está a menos de `seuil` px de un verdadero todavía libre.
    Devuelve (VP, FP, FN, distancias de los VP)."""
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
    """Percent Correct Score: % de imágenes cuya puntuación total predicha es exacta
    (una predicción None, calibración fallida, cuenta como error)."""
    v = list(scores_vrais); p = list(scores_predits)
    return float(np.mean([pp is not None and pp == vv for vv, pp in zip(v, p)]))


# ---------------------------------------------------------------------------
# 5 · Ficheros de resultados comunes (resultats/<approche>_<val|test>.csv)
# ---------------------------------------------------------------------------

COLONNES_RESULTATS = ['img_folder', 'img_name', 'dataset', 'score_vrai', 'score_predit',
                      'n_pointes_vraies', 'n_pointes_predites', 'calibration']


def ecrire_resultats(lignes, approche, partition, drive_dir=DRIVE_DIR):
    """lignes: lista de dicts con las claves de COLONNES_RESULTATS
    (calibration = 'annotee' o 'predite'). Escribe resultats/<approche>_<partition>.csv."""
    assert partition in ('val', 'test')
    res = pd.DataFrame(lignes)
    manquantes = set(COLONNES_RESULTATS) - set(res.columns)
    assert not manquantes, f'Faltan columnas: {manquantes}'
    dossier = os.path.join(drive_dir, 'resultats')
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, f'{approche}_{partition}.csv')
    res[COLONNES_RESULTATS].to_csv(chemin, index=False)
    for (d, c), g in res.groupby(['dataset', 'calibration']):
        print(f'{approche} · {partition} · {d} · calibración {c}: PCS {pcs(g.score_vrai, g.score_predit):.1%}'
              f' sobre {len(g)} imágenes')
    print('Escrito:', chemin)
    return chemin
