
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


print("🔹 Chargement du modèle, scaler et des noms de features...")
model = load_pickle(MODELS_DIR / "model.pkl")

scaler = load_pickle(MODELS_DIR / "scaler.pkl")
feature_names = load_pickle(MODELS_DIR / "feature_names.pkl")


def plot_feature_importances() -> str:
    """Crée un barplot des importances de features et retourne le chemin de l'image."""
    importances = model.feature_importances_
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(feature_names, importances)
    ax.set_xlabel("Importance")
    ax.set_title("Importance des caractéristiques")
    fig.tight_layout()

    filepath = PLOTS_DIR / "feature_importances.png"
    fig.savefig(filepath)
    plt.close(fig)
    return str(filepath)


def plot_input_summary(values: list[float]) -> str:
    """Barplot des valeurs d'entrée."""
    df = pd.DataFrame([values], columns=feature_names)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df.columns, df.iloc[0].values)
    ax.set_xticklabels(df.columns, rotation=45, ha="right")
    ax.set_title("Résumé des entrées")
    fig.tight_layout()

    filepath = PLOTS_DIR / "inputs_summary.png"
    fig.savefig(filepath)
    plt.close(fig)
    return str(filepath)


def plot_prediction_ci(mean_pred: float, lower: float, upper: float) -> str:
    """Barplot avec erreur représentant l'intervalle de confiance."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(["Prix estimé"], [mean_pred])
    ax.errorbar(
        ["Prix estimé"],
        [mean_pred],
        yerr=[[mean_pred - lower], [upper - mean_pred]],
        fmt="none",
        capsize=10,
    )
    ax.set_ylabel("Prix (en $)")
    ax.set_title("Intervalle de confiance à 95%")
    fig.tight_layout()

    filepath = PLOTS_DIR / "prediction_ci.png"
    fig.savefig(filepath)
    plt.close(fig)
    return str(filepath)


def predict_house_price(
    square_feet: float,
    bedrooms: int,
    bathrooms: int,
    age_years: float,
    lot_size: float,
    garage_spaces: int,
    neighborhood_score: float,
):
    x = np.array([[square_feet, bedrooms, bathrooms, age_years,
                   lot_size, garage_spaces, neighborhood_score]])

    x_scaled = scaler.transform(x)


    tree_predictions = np.array([est.predict(x_scaled)[0] for est in model.estimators_])
    mean_pred = float(tree_predictions.mean())
    std_pred = float(tree_predictions.std())

    lower = float(mean_pred - 1.96 * std_pred)
    upper = float(mean_pred + 1.96 * std_pred)

    ci_text = f"Intervalle de confiance 95% : [{lower:,.0f} ; {upper:,.0f}] $"

    values = [
        square_feet,
        bedrooms,
        bathrooms,
        age_years,
        lot_size,
        garage_spaces,
        neighborhood_score,
    ]

    fi_path = plot_feature_importances()
    inputs_path = plot_input_summary(values)
    ci_path = plot_prediction_ci(mean_pred, lower, upper)

    return mean_pred, ci_text, fi_path, inputs_path, ci_path


with gr.Blocks(title="Prédiction de prix immobiliers") as demo:
    gr.Markdown("# 🏡 Prédicteur de prix immobiliers")
    gr.Markdown(
        "Entrez les caractéristiques de la maison pour obtenir une estimation du prix "
        "et un intervalle de confiance."
    )

    with gr.Row():
        with gr.Column():
            square_feet = gr.Slider(
                minimum=300,
                maximum=4000,
                step=10,
                value=1200,
                label="Surface (square feet)",
            )
            bedrooms = gr.Slider(
                minimum=1,
                maximum=6,
                step=1,
                value=3,
                label="Nombre de chambres",
            )
            bathrooms = gr.Slider(
                minimum=1,
                maximum=4,
                step=1,
                value=2,
                label="Nombre de salles de bain",
            )
            age_years = gr.Slider(
                minimum=0,
                maximum=80,
                step=1,
                value=10,
                label="Âge de la maison (années)",
            )
            lot_size = gr.Slider(
                minimum=50,
                maximum=1500,
                step=10,
                value=500,
                label="Taille du terrain (m²)",
            )
            garage_spaces = gr.Slider(
                minimum=0,
                maximum=4,
                step=1,
                value=1,
                label="Places de garage",
            )
            neighborhood_score = gr.Slider(
                minimum=1,
                maximum=10,
                step=0.5,
                value=7.0,
                label="Score du quartier (1-10)",
            )

            predict_btn = gr.Button("Prédire le prix")

        with gr.Column():
            price_output = gr.Number(
                label="Prix estimé ($)", precision=0
            )
            ci_output = gr.Textbox(
                label="Intervalle de confiance", interactive=False
            )

    with gr.Row():
        feat_importance_img = gr.Image(
            label="Importance des features", type="filepath"
        )
        input_summary_img = gr.Image(
            label="Résumé des entrées", type="filepath"
        )
        ci_img = gr.Image(
            label="Prédiction avec intervalle de confiance", type="filepath"
        )

    predict_btn.click(
        fn=predict_house_price,
        inputs=[
            square_feet,
            bedrooms,
            bathrooms,
            age_years,
            lot_size,
            garage_spaces,
            neighborhood_score,
        ],
        outputs=[
            price_output,
            ci_output,
            feat_importance_img,
            input_summary_img,
            ci_img,
        ],
    )


if __name__ == "__main__":
    demo.launch()
