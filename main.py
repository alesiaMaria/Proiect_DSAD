import pandas as pd
import numpy as np
from pandas.api.types import is_numeric_dtype
import os
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
os.makedirs("data_out", exist_ok=True)
os.makedirs("graphics",exist_ok=True)


#Functii
def nan_replace_df(t: pd.DataFrame):
    for c in t.columns:
        if any(t[c].isna()):
            if is_numeric_dtype(t[c]):
                t.fillna({c: t[c].mean()}, inplace=True)
            else:
                t.fillna({c: t[c].mode()[0]}, inplace=True)



# 1. Incarcare
date = pd.read_csv("data_in/dataset.csv", index_col=0)
print(date.shape)

# 2. Curatare
print(date.isna().sum())
nan_replace_df(date)
print(date.isna().sum().sum())

date = date.drop_duplicates()
print(date.shape)

# 3. Selectie genuri si variabile
genuri = ["pop", "rock", "classical", "hip-hop"]
variabile = ["danceability", "energy", "loudness", "speechiness", "acousticness",
             "instrumentalness", "liveness", "valence", "tempo"]
tinta = "track_genre"

t = date[date[tinta].isin(genuri)]
t = t.drop_duplicates(subset="track_id", keep=False)
print(t.shape)
print(t[tinta].value_counts())

t = t[variabile + [tinta]]
t.to_csv("data_out/date_curate.csv")

# 4. Statistici descriptive
descriere = t[variabile].describe().round(2)
print(descriere)
descriere.to_csv("data_out/statistici_descriptive.csv")

medii_gen = t.groupby(tinta)[variabile].mean().round(2)
print(medii_gen)
medii_gen.to_csv("data_out/medii_pe_gen.csv")

# 5. ACP
x_std = (t[variabile] - t[variabile].mean()) / t[variabile].std(ddof=0)
chi2, p_valoare = calculate_bartlett_sphericity(x_std)
print("Bartlett: chi2 =", round(chi2, 1), "p =", p_valoare)

kmo_variabile, kmo_total = calculate_kmo(x_std)
print("KMO total:", round(kmo_total, 3))
m = len(variabile)

R = x_std.corr()
print(R.round(2))

pca = PCA()
scoruri = pca.fit_transform(x_std)

varianta = pca.explained_variance_ratio_ * m
procent_cumulat = np.cumsum(pca.explained_variance_ratio_) * 100
print(varianta.round(2))
print(procent_cumulat.round(2))

nr_kaiser = sum(varianta > 1)
nr_80 = np.where(procent_cumulat > 80)[0][0] + 1
print("Kaiser:", nr_kaiser, "| 80%:", nr_80)

etichete_c = ["C" + str(i + 1) for i in range(m)]
corelatii = pd.DataFrame(np.corrcoef(x_std, scoruri, rowvar=False)[:m, m:],
                         index=variabile, columns=etichete_c)
print(corelatii.round(2))

R.round(3).to_csv("data_out/matrice_corelatie.csv")

tabel_varianta = pd.DataFrame({"Varianta": varianta,
                               "Procent cumulat": procent_cumulat},
                              index=etichete_c)
tabel_varianta.round(3).to_csv("data_out/varianta.csv")

pd.DataFrame(scoruri, index=t.index, columns=etichete_c).round(3).to_csv("data_out/scoruri.csv")

corelatii.round(3).to_csv("data_out/corelatii_factoriale.csv")

# 6. Grafice ACP
plt.figure(figsize=(9, 8))
plt.imshow(R, cmap="RdBu", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(m), variabile, rotation=45, ha="right")
plt.yticks(range(m), variabile)
for i in range(m):
    for j in range(m):
        plt.text(j, i, round(R.iloc[i, j], 2), ha="center", va="center", fontsize=8)
plt.title("Matricea de corelatie")
plt.tight_layout()
plt.savefig("graphics/matrice_corelatie.png")

plt.figure(figsize=(8, 5))
plt.bar(etichete_c, varianta)
plt.plot(etichete_c, varianta, color="red", marker="o")
plt.axhline(1, color="green", linestyle="--", label="Kaiser (varianta = 1)")
plt.xlabel("Componenta")
plt.ylabel("Varianta")
plt.title("Varianta explicata de componente")
plt.legend()
plt.savefig("graphics/varianta.png")

plt.figure(figsize=(7, 7))
unghi = np.linspace(0, 2 * np.pi, 200)
plt.plot(np.cos(unghi), np.sin(unghi), color="gray")
plt.axhline(0, color="gray")
plt.axvline(0, color="gray")
for v in variabile:
    plt.arrow(0, 0, corelatii.loc[v, "C1"], corelatii.loc[v, "C2"], color="blue", head_width=0.03)
    plt.text(corelatii.loc[v, "C1"], corelatii.loc[v, "C2"], v)
plt.xlabel("C1")
plt.ylabel("C2")
plt.title("Cercul corelatiilor")
plt.savefig("graphics/cerc_corelatii.png")

plt.figure(figsize=(8, 7))
for g in genuri:
    masca = t[tinta] == g
    plt.scatter(scoruri[masca, 0], scoruri[masca, 1], label=g, s=8, alpha=0.5)
plt.xlabel("C1")
plt.ylabel("C2")
plt.title("Melodiile in spatiul componentelor C1 si C2")
plt.legend()
plt.savefig("graphics/scoruri_C1_C2.png")
plt.show()


# 7. LDA
x = t[variabile]
y = t[tinta]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, stratify=y, random_state=42)
print(x_train.shape, x_test.shape)

model = LinearDiscriminantAnalysis()
model.fit(x_train, y_train)
print(model.classes_)
print(model.priors_.round(3))

predictii = model.predict(x_test)

acuratete_test = accuracy_score(y_test, predictii)
acuratete_train = model.score(x_train, y_train)
print("Acuratete test:", round(acuratete_test, 3))
print("Acuratete train:", round(acuratete_train, 3))

cm = confusion_matrix(y_test, predictii)
cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
print(cm_df)
cm_df.to_csv("data_out/matrice_confuzie.csv")

acuratete_clase = pd.Series(np.diag(cm) / cm.sum(axis=1), index=model.classes_)
print(acuratete_clase.round(3))
acuratete_clase.round(3).to_csv("data_out/acuratete_pe_clase.csv")

print(model.explained_variance_ratio_.round(3))

rezultate = pd.DataFrame({"Real": y_test, "Prezis": predictii})
rezultate.to_csv("data_out/predictii_test.csv")

# 8. Grafice LDA
plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(len(model.classes_)), model.classes_)
plt.yticks(range(len(model.classes_)), model.classes_)
for i in range(len(model.classes_)):
    for j in range(len(model.classes_)):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Gen prezis")
plt.ylabel("Gen real")
plt.title("Matricea de confuzie")
plt.savefig("graphics/matrice_confuzie.png")

z = model.transform(x_test)
z_df = pd.DataFrame(z[:, :2], index=x_test.index, columns=["Z1", "Z2"])
z_df[tinta] = y_test
centre = z_df.groupby(tinta).mean()
print(centre.round(2))

plt.figure(figsize=(8, 7))
for g in model.classes_:
    masca = z_df[tinta] == g
    plt.scatter(z_df.loc[masca, "Z1"], z_df.loc[masca, "Z2"], label=g, s=8, alpha=0.5)
plt.scatter(centre["Z1"], centre["Z2"], color="black", marker="X", s=200, label="centre")
plt.xlabel("Z1")
plt.ylabel("Z2")
plt.title("Melodiile pe axele discriminante Z1 si Z2")
plt.legend()
plt.savefig("graphics/axe_discriminante.png")

plt.figure(figsize=(8, 5))
for g in model.classes_:
    plt.hist(z_df.loc[z_df[tinta] == g, "Z1"], bins=30, alpha=0.5, label=g)
plt.xlabel("Z1")
plt.title("Distributia genurilor pe axa Z1")
plt.legend()
plt.savefig("graphics/distributie_Z1.png")
plt.show()


