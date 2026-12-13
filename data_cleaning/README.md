# Préparation et Nettoyage des Données (Data Cleaning)

## Confidentialité et accès au code / données
> **Note importante :** Conformément aux consignes de **Mme Nouhaila IGUERD**, les jeux de données bruts, le dataset nettoyé final ainsi que le code source de prétraitement ne sont **pas publiés sur ce dépôt public** en raison du caractère privé et confidentiel des données du campus.  
> L'intégralité des fichiers, notebooks et scripts de préparation a été transmise directement par courriel à la professeure.

---

## Résumé de la méthodologie appliquée

1. **Sources de données initiales**
   - **Compteurs énergétiques** : 356 792 relevés bruts (pas de 1 à 3 min) sur 12 canaux cumulatifs (en Ah) regroupés en 4 systèmes (Ondulable, Éclairage, Prises, Autres).
   - **Capteurs environnementaux** : 726 606 relevés bruts provenant de 10 capteurs (température, $\text{CO}_2$, humidité, éclairement, pression, COV).

2. **Alignement temporel (pas de 10 minutes)**
   - Rééchantillonnage des compteurs énergétiques par fenêtres de 10 minutes (`73 710` fenêtres conservées).
   - Alignement des mesures environnementales sur la même grille temporelle, résolution des doublons capteur/fenêtre et pivotement (`10 capteurs × 6 mesures = 60 variables`).

3. **Calcul des consommations et fusion**
   - Conversion des variations de compteurs cumulatifs en énergie active ($E = 230\text{ V} \times \Delta C$) sur les intervalles stricts de 10 minutes.
   - Jointure gauche un-à-un sur l'horodatage (`73 710` lignes fusionnées).

4. **Ingénierie des variables temporelles**
   - Création des variables calendaires (année, mois, jour, jour de la semaine, heure, minute, indicateur de week-end) et des encodages cycliques ($\sin / \cos$) pour l'heure, la semaine et le mois (`76` variables d'entrée au total).

5. **Séparation chronologique, imputation et cible future**
   - Découpage sans mélange aléatoire : **Train** (`15/12/2024` au `31/12/2025` — `54 893` lignes) et **Test** (`01/01/2026` au `09/04/2026` — `14 023` lignes).
   - Imputation des valeurs manquantes des capteurs par la médiane calculée **uniquement sur l'ensemble d'entraînement** afin d'éviter toute fuite de données (*data leakage*).
   - Construction de la variable cible (consommation totale sur les 10 prochaines minutes) uniquement lorsque l'intervalle suivant est exactement de 10 minutes et appartient à la même partition.
   - **Dataset final généré** : `68 916` observations et `84` colonnes[cite: 2, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20].
