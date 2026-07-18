from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score


def evaluate_models(models, X_test, y_test):
    results = []

    for name, model in models.items():
        predictions = model.predict(X_test)
        cm = confusion_matrix(y_test, predictions)
        ps = precision_score(y_test, predictions)
        rs = recall_score(y_test, predictions)
        acs = accuracy_score(y_test, predictions)
        fs = f1_score(y_test, predictions)

        results.append((name, cm, ps, rs, acs, fs))
        print(f"\n{name}")
        print("-" * 40)
        print("confusion_matrix :", cm)
        print("precision_score :", ps)
        print("recall_score:", rs)
        print("accuracy_score  :", acs)
        print("f1_score  :", fs)

    return results