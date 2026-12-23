import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def decision_support_alert(prediction):
    if prediction == "DoS":
        return "ALERT: DoS Attack Detected! Action: Block Source IP immediately."
    elif prediction == "Probe":
        return "ALERT: Port Scanning Detected! Action: Enable strict Firewall rules."
    else:
        return "STATUS: Normal Network Traffic. No action required."

if __name__ == "__main__":
    print("NIDS Predictive Decision Support Module Ready!")
    print(decision_support_alert("DoS"))
