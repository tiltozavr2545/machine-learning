"""Run with: python LAB_TMO_WEB.py."""

import base64
from io import BytesIO

import matplotlib
import tornado.ioloop
import tornado.web
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
NAMES = {"tree": "Дерево решений", "forest": "Случайный лес"}
wine = load_wine(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.25, stratify=wine.target, random_state=SEED,
)


def train_models(selected, depth, trees):
    models = {
        "tree": DecisionTreeClassifier(max_depth=depth, random_state=SEED),
        "forest": RandomForestClassifier(n_estimators=trees, random_state=SEED),
    }
    parameters = {"tree": f"Глубина {depth}", "forest": f"Деревьев {trees}"}
    results = []
    for key in selected:
        name = NAMES[key]
        prediction = models[key].fit(X_train, y_train).predict(X_test)
        figure, axis = plt.subplots(figsize=(4.5, 3.8), layout="constrained")
        ConfusionMatrixDisplay.from_predictions(
            y_test, prediction, labels=range(len(wine.target_names)),
            display_labels=wine.target_names, ax=axis, colorbar=False, cmap="Blues",
        )
        axis.set(title=name, xlabel="Предсказанный класс", ylabel="Истинный класс")
        image = BytesIO()
        figure.savefig(image, format="png", dpi=125)
        plt.close(figure)
        results.append({
            "name": name,
            "parameter": parameters[key],
            "correct": int((prediction == y_test).sum()),
            "accuracy": f"{accuracy_score(y_test, prediction):.2%}",
            "image": base64.b64encode(image.getvalue()).decode("ascii"),
        })
    return results


class LabPage(tornado.web.RequestHandler):
    def show(self, selected, depth, trees, results=(), error=""):
        self.render(
            "index.html", model_names=NAMES, selected=selected, depth=depth, trees=trees,
            train_count=len(y_train), test_count=len(y_test), results=results, error=error,
        )

    def get(self):
        self.show(list(NAMES), depth=4, trees=100)

    def post(self):
        choices = self.get_body_arguments("models")
        selected = [key for key in NAMES if key in choices]
        try:
            depth = int(self.get_body_argument("depth", "4"))
            trees = int(self.get_body_argument("trees", "100"))
            if not (1 <= depth <= 15 and 10 <= trees <= 200):
                raise ValueError
        except ValueError:
            self.set_status(400)
            self.show(selected, 4, 100, error="Проверьте диапазоны параметров.")
            return
        if not selected:
            self.show(selected, depth, trees, error="Выберите хотя бы одну модель.")
            return
        self.show(selected, depth, trees, train_models(selected, depth, trees))


if __name__ == "__main__":
    from pathlib import Path

    application = tornado.web.Application(
        [(r"/", LabPage)], template_path=str(Path(__file__).resolve().parent),
    )
    application.listen(8501, address="127.0.0.1")
    print("http://127.0.0.1:8501", flush=True)
    tornado.ioloop.IOLoop.current().start()
