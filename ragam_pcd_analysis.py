import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

import json
from itertools import combinations

import torch

counter = 1

OCT = 12

S = 0
R1 = 1
R2 = 2
R3 = 3
G1 = 2
G2 = 3
G3 = 4
M1 = 5
M2 = 6
P = 7
D1 = 8
D2 = 9
D3 = 10
N1 = 9
N2 = 10
N3 = 11
MEL_SA = S + OCT

SUB1 = "\u2081"
SUB2 = "\u2082"
SUB3 = "\u2083"
DOT_ABOVE = "\u0307"

ROOT = Path("ragams-pitches")

ALL_SWARAMS = [
    "S", f"R{SUB1}", f"R{SUB2}", f"G{SUB2}", f"G{SUB3}", f"M{SUB1}", f"M{SUB2}",
    "P", f"D{SUB1}", f"D{SUB2}", f"N{SUB2}", f"N{SUB3}", f"S{DOT_ABOVE}"
]

interesting_swarams = {
    "Ānandabhairavi": [S, R2, G2, M1, P, D2],
    "Aṭāna": [S, R2, G2, M1, P, D2, N2],
    "Bēgaḍa": [S, R2, G3, M1, P, D2, N2, N3],
    "Behāg": [S, R2, G3, M1, M2, P, D2, N3],
    "Bhairavi": [S, R2, G2, M1, P, D1, D2, N2],
    "Bilahari": [S, R2, G3, M1, P, D2, N3],
    "Dēvagāndhāri": [S, R2, G3, M1, P, D2, N2, N3],
    "Dhanyāsi": [S, R1, G2, M1, P, D1, N2],
    "Gauḷa": [S, R1, G3, M1, P, N3],
    "Harikāmbhōji": [S, R2, G3, M1, P, D2, N2],
    "Hussēnī": [S, R2, G2, M1, P, D1, D2, N2],
    "Kalyāṇi": [S, R2, G3, M2, P, D2, N3],
    "Kamās": [S, R2, G3, M1, P, D2, N2],
    "Kāmavardani": [S, R1, G3, M2, P, D1, N3],
    "Kāṁbhōji": [S, R2, G3, M1, P, D2, N2, N3],
    "Kānaḍa": [], # TODO
    "Kāpi": [S, R2, G2, G3, M1, P, D2, N2, N3],
    "Karaharapriya": [S, R2, G2, M1, P, D2, N2],
    "Kēdāragauḷa": [S, R2, G3, M1, P, D2, N2],
    "Madhyamāvati": [S, R2, M1, P, N2],
    "Māyāmāḷavagauḷa": [S, R1, G3, M1, P, D1, N3],
    "Mōhanaṁ": [S, R2, G3, P, D2],
    "Mukhāri": [S, R2, G2, M1, P, D1, D2, N2],
    "Nāṭa": [S, R3, G3, M1, P, N3],
    "Nāṭakurinji": [], # TODO
    "Pūrvīkaḷyāṇi": [S, R1, G3, M2, P, D2, N3],
    "Rītigauḷa": [S, R2, G2, M1, P, D2, N2],
    "Sahānā": [S, R2, G3, M1, P, D2, N2],
    "Sāma": [], # TODO
    "Śankarābharaṇaṁ": [S, R2, G3, M1, P, D2, N3],
    "Ṣanmukhapriya": [S, R2, G2, M2, P, D1, N2],
    "Sāvēri": [S, R1, G3, M1, P, D1, N3],
    "Sencuruṭṭi": [], # TODO
    "Sindhubhairavi": [S, R1, G2, M1, P, D1, N2],
    "Śrī": [S, R2, G2, M1, P, N2],
    "Śrīranjani": [S, R2, G2, M1, D2, N2],
    "Suraṭi": [S, R2, M1, P, D2, N2],
    "Tōḍi": [S, R1, G2, M1, P, D1, N2],
    "Varāḷi": [S, R1, G1, M2, P, D1, N3],
    "Yadukula kāṁbōji": [] # TODO
}

correct_tonics_orig = torch.load('corrected_tonics.pt', weights_only=False)
correct_tonics = {k.name: v for k, v in correct_tonics_orig.items()}

# TODO:
#  - fix the tonics issues
#  - fix the thodi issues

# --------------------------------------------------
# DATA PROCESSING
# --------------------------------------------------


def get_data(path: str, verbose=False):
    if verbose:
        print(f"Path: {path}")
    
    pitches = np.loadtxt(next(path.glob("*pitches.txt"), None), dtype=float)
    tonic = np.loadtxt(next(path.glob("*tonic.txt"), None), dtype=float)
    confidences = np.loadtxt(next(path.glob("*confidences.txt"), None), dtype=float)

    if path.name in correct_tonics:
        tonic = correct_tonics[path.name]

    # interestingly, i think this line should remain commented becuase gamakam predictions are, by nature, low accuracy
    # pitches = pitches[confidences > 0.75]

    return (pitches, tonic)


# --------------------------------------------------
# RAGAM PROCESSING
# --------------------------------------------------


def get_ragam(ragam: str, highlights: list=[], start=S, end=S + OCT, base_color: str="red", highlight_color: str="green"):
    """
    Returns a dictionary of the form:
    {
        0: "green",
        2: "red",
        3: "red"
    }

    or have it as a max instead of n_avar
    have it as start and stop
    """

    scale = interesting_swarams[ragam]

    result = {}

    for pitch in range(start, end + 1):
        swaram = pitch % OCT
        if swaram in scale:
            if swaram in highlights:
                result[pitch] = highlight_color
            else:
                result[pitch] = base_color

    return result


# --------------------------------------------------
# PLOTTING RAW FREQUENCIES
# --------------------------------------------------


def plot_frequency(ragam: str, path: str, title: str, save: bool=None,
                   xlabel: str="Frequency (hz)", ylabel: str="Number of Occurances"):
    global counter
    plt.figure(counter) # creates a new figure to display

    pitches, tonic = get_data(path)

    if tonic == -1:
        return plt

    ragam = get_ragam(ragam)
    for swaram in ragam.keys():
        p = tonic * (2 ** (swaram / 12))
        plt.axvline(x=p, color=ragam[swaram], linestyle="--", linewidth=1)

    plt.hist(pitches, bins=250)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title, fontsize=10)

    if save is not None:
        plt.savefig(save + ".png", dpi=300, bbox_inches="tight")

    counter += 1
    
    return plt


# --------------------------------------------------
# CALCULATING PCDS
# --------------------------------------------------


def get_pitch_song(song_path):
    """Gets the pitches of a song but discards anything under low pa"""

    pitches, tonic = get_data(song_path)
    pitch_classes = [OCT * np.log2(p/tonic) for p in pitches]
    pitch_classes = [p % OCT for p in pitch_classes if p >= P - OCT]
    return pitch_classes


def valid_folder(path):
    return path.name[-8:] != "DS_Store"
    

def get_pitch_dir(ragam_path, exclude=[]):
    """
    Gets the pitch of all songs in a directory, for each song individually

    Returns pitch classes of the form:
    [
        [0, 12, 3, 4, ...],
        [1, 2, 9, 5, ...],
        etc. for each of the 12 songs in a directory
    ]
    """
    return [get_pitch_song(krithi) for krithi in ragam_path.iterdir() if krithi not in exclude and valid_folder(krithi)]


def get_titles_dir(ragam_path):
    """Returns a list of ittles of krithis in a ragam directory"""
    return [krithi.name for krithi in ragam_path.iterdir() if valid_folder(krithi)]


def get_pitch_ragam(ragam_path, exclude=[]):
    """
    Gets the pitch for a ragam, combining all songs

    Returns all pitches in a ragam of the form:
    [1, 2, 9, 5, 0, 12, 3, 4, ...] (all songs are added together) -> use other method
    """
    dir_pitches = get_pitch_dir(ragam_path, exclude=exclude)
    return [pitch for krithi in dir_pitches for pitch in krithi]


# --------------------------------------------------
# PLOTTING PCDS
# --------------------------------------------------


def plot_pcd(ragam: str, pitch_classes: list, normalize: bool=True, ragam_lines=True,
             xlabel: str="Pitch Class", ylabel: str="Number of Occurances", new_fig=True, **kwargs):
    """Plots a singular pitch distribution"""

    title = kwargs.pop("title", f"Pitch Class Distribution (Rāgam {ragam})")
    highlights = kwargs.pop("highlights", [])

    if new_fig:
        global counter
        plt.figure(counter) # creates a new figure to display
        counter += 1

    if normalize:
        ylabel = "Relative Frequency"

    ragam = get_ragam(ragam, highlights=highlights)

    if ragam_lines:
        for swaram in ragam.keys():
            plt.axvline(x=swaram, color=ragam[swaram], linestyle="--", linewidth=1)

    plt.hist(pitch_classes, bins=250, density=normalize, **kwargs)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title, fontsize=10)

    x = range(0, OCT + 1)
    plt.xticks(x, labels=ALL_SWARAMS)


def plot_pcd_song(song_path: Path, ragam_lines=True, **kwargs):
    """Plots a pitch class distribution for a specific song"""

    path_parts = song_path.relative_to(ROOT).parts
    ragam = path_parts[0] # gets the ragam name from the path of the song
    title = path_parts[1] # name of song

    pitch_classes = get_pitch_song(song_path)
    
    plot_pcd(ragam, pitch_classes, title, ragam_lines=ragam_lines, **kwargs)


def plot_pcds_dir(ragam: str, ragam_lines=True, **kwargs):
    """Plots a list of of pitch class distributions"""

    ragam_path = Path(f"ragams-pitches/{ragam}")
    pitch_classes = get_pitch_dir(ragam_path)
    titles = get_titles_dir(ragam_path)
    print(titles)

    for (pitch_class, title) in zip(pitch_classes, titles):
        plot_pcd(ragam, pitch_class, ragam_lines=ragam_lines, title=title, **kwargs)


def plot_pcd_ragam(ragam: str, exclude=[], ragam_lines=True, **kwargs):
    """Plots a combined pitch class distribution for an entire ragam"""

    print(f"Plotting PCD of {ragam}")

    ragam_path = Path(f"ragams-pitches/{ragam}")
    pitch_class = get_pitch_ragam(ragam_path, exclude=exclude)
    plot_pcd(ragam, pitch_class, title=f"Pitch Class Distribution (Rāgam {ragam})",
             ragam_lines=ragam_lines, **kwargs)


def plot_pcd_ragams(ragams: list[str]):
    COLORS = ["red", "blue", "green"]

    for i in range(len(ragams)):
        plot_pcd_ragam(
            ragam=ragams[i],
            color=COLORS[i],
            alpha=0.5,
            label=ragams[i],
            ragam_lines=False,
            new_fig=(i == 0) # true only for the first figure
        )

    if len(ragams) == 2:
        plt.title(f"Comparing {ragams[0]} and {ragams[1]}")
    elif len(ragams) == 3:
        plt.title(f"Comparing {ragams[0]}, {ragams[1]}, and {ragams[2]}")

    plt.legend()


# --------------------------------------------------
# FINDING SIMILARITY
# --------------------------------------------------


def similarity(pitch1, pitch2, bins=250):
    pcd1, bin_edges = np.histogram(pitch1, bins=bins, density=True)
    pcd2, _ = np.histogram(pitch2, bins=bins, density=True)
    bin_width = bin_edges[1] - bin_edges[0]

    similarity = 0
    for i in range(bins):
        similarity += min(pcd1[i], pcd2[i]) * bin_width

    return similarity


def ragam_similarity(ragam1, ragam2, exclude=[], **kwargs):
    path_ragam1 = Path(f"ragams-pitches/{ragam1}")
    path_ragam2 = Path(f"ragams-pitches/{ragam2}")

    pitch_class1 = get_pitch_ragam(path_ragam1, exclude=exclude)
    pitch_class2 = get_pitch_ragam(path_ragam2, exclude=exclude)

    score = similarity(pitch_class1, pitch_class2)

    print(f"{ragam1} and {ragam2} have a similarity of {(100 * score):.2f}%.")

    return score.item()


# --------------------------------------------------
# TESTING
# --------------------------------------------------

# madhyamavathi = get_ragam("Madhyamāvati", start=N2 - OCT, end=R2 + OCT)
# nadupai = Path('ragams-pitches/Madhyamāvati/O__S__Thyagarajan---December_Season_2003---Nadupai')
# plot_frequency("Madhyamāvati", nadupai, "Frequency Distribution in Nādupai Palikēru (Rāgam Madhyamāvati)")

# thodi = make_ragam([S, R1, G2, M1, P, D1, N2])
# ninne = Path('ragams-pitches/Tōḍi/Nisha_P_Rajagopal---December_Season_2008---Ninne_Nammi_Naanu')
# dasharathi = Path('ragams-pitches/Tōḍi/T__M__Krishna---Madrasil_Margazhi_2006---Dasarathi_Ni')

# shanmukhapriya = make_ragam([S, R2, G2, M2, P, D1, N2])
# marivere = Path('ragams-pitches/Ṣanmukhapriya/T__M__Krishna---December_Season_2001---Mariveradikkevaraiya_Rama')

# plot_frequency(thodi, ninne, "Frequency Distribution in Ninne Namminanu (Rāgam Thodi)",)

# nadupai_pitch_classes = get_pitch_song(nadupai)
# plot_pitch(madhyamavathi, nadupai_pitch_classes, "Pitch Class Distribution in Nādupai Palikēru (Rāgam Madhyamāvati)")

# madhyamavathi = get_ragam("Madhyamāvati")
# madhyamavathi_path = Path("ragams-pitches/Madhyamāvati")
# madhyamavathi_pitch_classes = get_pitch_dir(madhyamavathi_path)
# madhyamavathi_titles = get_titles_dir(madhyamavathi_path)
# plot_pcds(madhyamavathi, madhyamavathi_pitch_classes, madhyamavathi_titles)

# ---

# for ragam in arohanams.keys():
#     ragam_path = Path(f"ragams-pitches/{ragam}")
#     print(ragam_path)
#     ragam_pitch_classes = get_pitch_ragam(ragam_path)
#     ragam_scale = make_ragam(arohanams[ragam])
#     plot_pitch(ragam_scale, ragam_pitch_classes, f"Pitch Class Distribution of Rāgam {ragam}")

# ---

# Plotting PCD for Bhairavi:
# plot_pcd_ragam("Bhairavi", normalize=True)

# Plotting PCD for TMK Balagopala on PCD for Bhairavi
# path_tmk_balagopala = PATH/Path("Bhairavi/T__M__Krishna---December_Season_2009---Balagopala_Special_Note_by_T_M_Krishna")
# bhairavi_path = PATH/Path("Bhairavi")
# plot_pcd_song(path_tmk_balagopala, color="red", alpha=0.5, label="TMK Balagopala")
# plot_pcd_ragam("Bhairavi", exclude=[path_tmk_balagopala], new_fig=False, color="blue", alpha=0.5, label="Other Bhairavi")
# plt.title("TMK Balagopala Compared to Bhairavi Baseline")
# plt.legend()

# Finds the similarity score between TMK Balagopala and Bhairavi
# balagopala_pitch = get_pitch_song(path_tmk_balagopala)
# bhairavi_pitch = get_pitch_ragam(bhairavi_path, exclude=[path_tmk_balagopala])
# print(similarity(balagopala_pitch, bhairavi_pitch))

# Spamming ragams
# for i in range(10, 20):
#     plot_pcd_ragam(list(interesting_swarams)[i])

# plot_pcd_ragam("Māyāmāḷavagauḷa", color="red", alpha=0.5, label="Māyāmāḷavagauḷa", ragam_lines=False)
# plot_pcd_ragam("Śankarābharaṇaṁ", color="blue", alpha=0.5, label="Śankarābharaṇaṁ", ragam_lines=False, new_fig=False)
# plt.title("Comparing Māyāmāḷavagauḷa with Śankarābharaṇaṁ")
# plt.legend()

# plot_pcd_ragam("Karaharapriya", color="red", alpha=0.5, label="Karaharapriya", ragam_lines=False)
# plot_pcd_ragam("Rītigauḷa", color="blue", alpha=0.5, label="Rītigauḷa", ragam_lines=False, new_fig=False)
# plt.title("Comparing Karaharapriya with Rītigauḷa")
# plt.legend()

# plot_pcd_song(song_path=ROOT/Path("Śrīranjani/M_S__Subbulakshmi---Paddhatti_-_M_S_Subbulakshmi_-_Live_In_Concert_1956---Gajavadana"))


# --------------------------------------------------
# FIGURES FOR ARTICLE
# --------------------------------------------------


def save(name):
    plt.savefig(name, dpi=300, bbox_inches="tight")


def generate_sanjay_kapali():
    sanjay_mohanam_path = ROOT/Path("Mōhanaṁ/Sanjay_Subrahmanyan---Kutcheri,_Live_at_Gokhale_Hall---Kapali")
    plot_pcd_song(song_path=sanjay_mohanam_path, title="Kapali (Ragam Mōhanaṁ), Sanjay Subrahmanyan")
    save("sanjay_kapali.png")


def generate_sanjay_sriranjani():
    sanjay_sriranjani_path = ROOT/Path("Śrīranjani/Sanjay_Subrahmanyan---December_Season_2000---Ini_Oru_Kanam") # Papanasam Sivan krithi
    plot_pcd_song(song_path=sanjay_sriranjani_path, title="Ini Oru Kanam (Ragam Śrīranjani), Sanjay Subrahmanyan")
    save("sanjay_sriranjani.png")


def generate_mayamalvagowlai():
    plot_pcd_ragam(ragam="Māyāmāḷavagauḷa")
    save("mayamalavagowlai.png")


def generate_saveri():
    plot_pcd_ragam(ragam="Sāvēri")
    save("saveri.png")


def generate_mayamalavagowlai_saveri():
    plot_pcd_ragams(ragams=["Māyāmāḷavagauḷa", "Sāvēri"])
    save("mayamalvagowlai_saveri.png")


def generate_mayamalavagowlai_shankarabharanam():
    plot_pcd_ragams(ragams=["Māyāmāḷavagauḷa", "Śankarābharaṇaṁ"])
    save("mayamalvagowlai_shankarabharanam.png")


def similarity_mayamalavagowlai_shankarabharanam():
    ragam_similarity("Māyāmāḷavagauḷa", "Śankarābharaṇaṁ")


def various_similarity_scores():
    """Finds the similarity of Mayamalavagowlai with every other ragam"""
    
    BASE_RAGAM = "Māyāmāḷavagauḷa"
    similarities = {}
    for ragam in interesting_swarams:
        similarities[ragam] = ragam_similarity(BASE_RAGAM, ragam)

    print(similarities)


def find_all_similarities():
    """Creates a matrix of the similarities of every ragam with every other ragam"""

    similarities = {ragam1: {} for ragam1 in interesting_swarams}
    for ragam1, ragam2 in combinations(interesting_swarams, 2):
        sim = ragam_similarity(ragam1, ragam2)
        similarities[ragam1][ragam2] = sim
        similarities[ragam2][ragam1] = sim
    
    with open("all_similarities.json", "w") as f:
        json.dump(similarities, f, indent=4)

    return similarities


def analyze_similarities():
    """Finds the most and least similar pair of ragams"""

    with open("all_similarities.json", "r") as f:
        similarities = json.load(f)

    madhyama_shruti = ["Sencuruṭṭi"]

    pairs = [
        (r1, r2, sim)
        for r1, row in similarities.items()
        for r2, sim in row.items()
        if r1 < r2 and r1 not in madhyama_shruti and r2 not in madhyama_shruti
    ]

    pairs.sort(key=lambda x: x[2])

    print("Top 5 similarities:")
    for r1, r2, sim in reversed(pairs[-5:]):
        print(f"{r1} - {r2}: {(100*sim):.2f}%")

    print("\nBottom 5 similarities:")
    for r1, r2, sim in pairs[:5]:
        print(f"{r1} - {r2}: {(100*sim):.2f}%")


def generate_begada_yadukula_kambhoji():
    """Two most similar ragams"""
    plot_pcd_ragams(ragams=["Bēgaḍa", "Yadukula kāṁbōji"])
    ragam_similarity("Bēgaḍa", "Yadukula kāṁbōji")
    save("begada_yadukula_kambhoji.png")


def generate_pantuvarali_sriranjani():
    """Two least similar ragams"""
    plot_pcd_ragams(ragams=["Kāmavardani", "Śrīranjani"])
    ragam_similarity("Kāmavardani", "Śrīranjani")
    save("pantuvarali_sriranjani.png")


def generate_sriranjani_reethigowlai():
    """Common allied ragams"""
    plot_pcd_ragams(ragams=["Śrīranjani", "Rītigauḷa"])
    ragam_similarity("Śrīranjani", "Rītigauḷa")
    save("sriranjani_reethigowlai.png",)


def generate_reethigowlai_anandabhairavi():
    """Common allied ragams"""
    plot_pcd_ragams(ragams=["Rītigauḷa", "Ānandabhairavi"])
    ragam_similarity("Rītigauḷa", "Ānandabhairavi")
    save("reethigowlai_anandabhairavi.png")


# def generate_madhyamavathi_sri():
#     """Common allied ragams"""
#     plot_pcd_ragams(ragams=["Madhyamāvati", "Śrī"])
#     ragam_similarity("Madhyamāvati", "Śrī")
#     plt.savefig("madhyamavathi_sri.png", dpi=300, bbox_inches="tight")


def generate_sindhubhairavi():
    plot_pcd_ragam("Sindhubhairavi")
    save("sindhubhairavi.png")


def generate_tmk_balagopala():
    path_tmk_balagopala = ROOT/Path("Bhairavi/T__M__Krishna---December_Season_2009---Balagopala_Special_Note_by_T_M_Krishna")
    bhairavi_path = ROOT/Path("Bhairavi")
    plot_pcd_ragam("Bhairavi", exclude=[path_tmk_balagopala], color="red", alpha=0.5, label="Other Bhairavi")
    plot_pcd_song(path_tmk_balagopala, color="blue", alpha=0.5, new_fig=False, label="TMK Balagopala")
    plt.title("T. M. Krishna's Balagopala Compared to Other Bhairavi Recordings")
    plt.legend()
    save("tmk_balagopala.png")

    # Finds the similarity score between TMK Balagopala and Bhairavi
    balagopala_pitch = get_pitch_song(path_tmk_balagopala)
    bhairavi_pitch = get_pitch_ragam(bhairavi_path, exclude=[path_tmk_balagopala])
    similarity(balagopala_pitch, bhairavi_pitch)


generate_tmk_balagopala()


plt.show()
