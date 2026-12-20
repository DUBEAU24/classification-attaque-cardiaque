import numpy as np
import pandas as pd

COLONNES_CATEGORIELLES = ["Gender", "State", "Specialty"]

def ajouter_variables(df):
    df = df.copy()
    # Les coûts Medicare ne dépassent jamais 500 : indicateur très discriminant
    df["Cout_Inferieur_500"] = (df["Avg_Out_Of_Pocket_Cost"] <= 500).astype(int)
    # Coût en échelle logarithmique : distribution plus régulière pour le réseau
    df["Log_Cout"] = np.log1p(df["Avg_Out_Of_Pocket_Cost"])
    # Coût par visite : échelle logarithmique pour éviter les valeurs extrêmes
    df["Log_Cout_Par_Visite"] = np.log1p(df["Avg_Out_Of_Pocket_Cost"] / (df["Visits_Last_Year"] + 1))
    # Part de rendez-vous manqués
    df["Taux_Rdv_Manques"] = df["Missed_Appointments"] / (df["Visits_Last_Year"] + 1)
    # Satisfaction globale moyenne
    df["Satisfaction_Moyenne"] = df[["Overall_Satisfaction", "Wait_Time_Satisfaction",
                                     "Staff_Satisfaction", "Provider_Rating"]].mean(axis=1)
    return df
# 6. VARIABLES DÉRIVÉES 



