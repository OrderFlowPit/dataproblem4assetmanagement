"""
Script de simulation de stratégie CPPI (Constant Proportion Portfolio Insurance)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path


def cppi_strategy(prices, floor_level=0.90, multiplier=3, W0=100, rf=0.0, rebalance_freq='D'):
    """
    Implémente la stratégie CPPI (Constant Proportion Portfolio Insurance)
    
    Paramètres:
    -----------
    prices : pd.Series ou pd.DataFrame
        Prix de l'actif risqué (index = dates)
    floor_level : float
        Niveau du floor en pourcentage de la richesse initiale (ex: 0.90 = 90%)
    multiplier : float
        Multiplicateur pour l'allocation risquée
    W0 : float
        Richesse initiale
    rf : float
        Taux sans risque (par période)
    rebalance_freq : str
        Fréquence de rééquilibrage : 'D' (daily), 'W' (weekly), 'M' (monthly)
    
    Retourne:
    ---------
    pd.DataFrame avec les colonnes : wealth, risky_weight, cushion
    """
    
    # Convertir les prix en rendements quotidiens
    if isinstance(prices, pd.DataFrame):
        # Si DataFrame, prendre la première colonne ou chercher 'Price'/'Adj Close'
        if 'Price' in prices.columns:
            price_series = prices['Price']
        elif 'Adj Close' in prices.columns:
            price_series = prices['Adj Close']
        elif 'Close' in prices.columns:
            price_series = prices['Close']
        else:
            price_series = prices.iloc[:, 0]
    else:
        price_series = prices
    
    # S'assurer que l'index est un DatetimeIndex
    if not isinstance(price_series.index, pd.DatetimeIndex):
        price_series.index = pd.to_datetime(price_series.index)
    
    # Calculer les rendements quotidiens
    returns = price_series.pct_change().dropna()
    
    # Resampler selon la fréquence de rééquilibrage
    if rebalance_freq == 'D':
        returns_rebalanced = returns
    elif rebalance_freq == 'W':
        # Resample en semaine (last day of week)
        # Calculer le rendement cumulé sur la semaine
        returns_rebalanced = returns.resample('W').apply(lambda x: (1 + x).prod() - 1)
    elif rebalance_freq == 'M':
        # Resample en mois (last day of month)
        # Calculer le rendement cumulé sur le mois
        returns_rebalanced = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    else:
        raise ValueError("rebalance_freq doit être 'D', 'W' ou 'M'")
    
    # Initialiser les variables
    n_periods = len(returns_rebalanced)
    wealth = np.zeros(n_periods + 1)
    risky_weight = np.zeros(n_periods + 1)
    cushion = np.zeros(n_periods + 1)
    
    # Richesse initiale
    wealth[0] = W0
    floor = W0 * floor_level
    
    # Boucle principale CPPI
    for t in range(n_periods):
        # Calculer le cushion
        cushion[t] = wealth[t] - floor
        
        # Allocation risquée
        risky_allocation = multiplier * cushion[t]
        
        # Contrainte "no leverage" : risky_allocation ∈ [0, wealth[t]]
        risky_allocation = max(0, min(risky_allocation, wealth[t]))
        
        # Allocation sûre (cash)
        safe_allocation = wealth[t] - risky_allocation
        
        # Poids risqué
        risky_weight[t] = risky_allocation / wealth[t] if wealth[t] > 0 else 0
        
        # Mise à jour de la richesse
        r_t = returns_rebalanced.iloc[t]
        wealth[t + 1] = risky_allocation * (1 + r_t) + safe_allocation * (1 + rf)
        
        # Mise à jour du floor (optionnel : floor peut être constant ou ajusté)
        # Ici, on garde le floor constant
    
    # Créer le DataFrame de résultats
    # Ajouter la date initiale pour avoir la même longueur
    if len(returns_rebalanced) > 0:
        # Calculer la date initiale (un jour avant la première date de rééquilibrage)
        if rebalance_freq == 'D':
            initial_date = returns_rebalanced.index[0] - pd.Timedelta(days=1)
        elif rebalance_freq == 'W':
            initial_date = returns_rebalanced.index[0] - pd.Timedelta(weeks=1)
        else:  # 'M'
            initial_date = returns_rebalanced.index[0] - pd.DateOffset(months=1)
        
        dates = [initial_date] + list(returns_rebalanced.index)
    else:
        dates = pd.date_range(start='2000-01-01', periods=len(wealth), freq='D')
    
    results = pd.DataFrame({
        'wealth': wealth,
        'risky_weight': risky_weight,
        'cushion': cushion
    }, index=dates[:len(wealth)])
    
    return results


def load_sp500_data(file_path='data/sp500.xlsx'):
    """
    Charge les données du S&P500 depuis un fichier Excel
    
    Paramètres:
    -----------
    file_path : str
        Chemin vers le fichier Excel
    
    Retourne:
    ---------
    pd.Series ou pd.DataFrame avec les prix
    """
    # Convertir en Path pour gérer les chemins relatifs/absolus
    file_path_obj = Path(file_path)
    
    # Si le fichier n'existe pas avec le chemin donné, chercher dans le répertoire courant
    if not file_path_obj.exists():
        # Essayer juste le nom du fichier dans le répertoire courant
        current_dir = Path.cwd()
        alt_path = current_dir / file_path_obj.name
        if alt_path.exists():
            file_path = str(alt_path)
        else:
            # Essayer avec le chemin complet
            file_path = str(file_path_obj.resolve())
    
    try:
        df = pd.read_excel(file_path)
        
        # Identifier automatiquement la colonne de prix
        if 'Price' in df.columns:
            price_col = 'Price'
        elif 'Adj Close' in df.columns:
            price_col = 'Adj Close'
        elif 'Close' in df.columns:
            price_col = 'Close'
        else:
            # Prendre la première colonne numérique
            price_col = df.select_dtypes(include=[np.number]).columns[0]
        
        # Si la première colonne est une date, l'utiliser comme index
        if df.iloc[:, 0].dtype == 'datetime64[ns]' or pd.api.types.is_datetime64_any_dtype(df.iloc[:, 0]):
            df.set_index(df.columns[0], inplace=True)
        elif 'Date' in df.columns:
            df.set_index('Date', inplace=True)
        elif 'DATE' in df.columns:
            df.set_index('DATE', inplace=True)
        
        # S'assurer que l'index est datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        # Retourner la série de prix
        prices = df[price_col]
        prices = prices.dropna()
        
        print(f"✓ Données chargées : {len(prices)} observations")
        print(f"✓ Colonne utilisée : {price_col}")
        print(f"✓ Période : {prices.index[0]} à {prices.index[-1]}")
        
        return prices
        
    except FileNotFoundError:
        print(f"❌ Erreur : Fichier '{file_path}' non trouvé")
        print(f"   Vérifiez que le fichier existe dans le dossier 'data/'")
        raise
    except Exception as e:
        print(f"❌ Erreur lors du chargement : {e}")
        raise


def plot_results(results_dict, param_name):
    """
    Affiche les graphiques pour les résultats CPPI
    
    Paramètres:
    -----------
    results_dict : dict
        Dictionnaire avec les résultats (clé = nom, valeur = DataFrame)
    param_name : str
        Nom du paramètre varié (pour le titre)
    """
    n_sims = len(results_dict)
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    
    # Graphique 1 : Wealth over time
    ax1 = axes[0]
    for name, results in results_dict.items():
        ax1.plot(results.index, results['wealth'], label=name, linewidth=2)
    
    # Laisser matplotlib calculer automatiquement les limites avec une marge
    ax1.autoscale(enable=True, axis='y', tight=False)
    ax1.margins(y=0.1)  # Ajouter 10% de marge en haut et en bas
    
    ax1.set_title(f'Wealth Over Time - {param_name}', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Date', fontsize=13)
    ax1.set_ylabel('Wealth', fontsize=13)
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelsize=11)  # S'assurer que les ticks sont visibles
    
    # Graphique 2 : Risky weight over time
    ax2 = axes[1]
    for name, results in results_dict.items():
        ax2.plot(results.index, results['risky_weight'], label=name, linewidth=2)
    
    # Laisser matplotlib calculer automatiquement les limites avec une marge généreuse
    ax2.autoscale(enable=True, axis='y', tight=False)
    ax2.margins(y=0.15)  # Ajouter 15% de marge en haut et en bas pour mieux voir
    
    ax2.set_title(f'Risky Weight Over Time - {param_name}', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=13)
    ax2.set_ylabel('Risky Weight', fontsize=13)
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelsize=11)  # S'assurer que les ticks sont visibles
    
    plt.tight_layout(pad=3.0)
    plt.show()


if __name__ == "__main__":
    print("=" * 60)
    print("SIMULATION STRATÉGIE CPPI")
    print("=" * 60)
    print()
    
    # 1. Charger les données
    print("📊 Chargement des données...")
    # Essayer d'abord avec data_CPPI.xlsx dans le répertoire courant
    current_dir = Path.cwd()
    file_paths = [
        'data_CPPI.xlsx',
        str(current_dir / 'data_CPPI.xlsx'),
        'data/sp500.xlsx',
        'sp500.xlsx'
    ]
    prices = None
    
    for file_path in file_paths:
        try:
            print(f"   Tentative avec : {file_path}")
            prices = load_sp500_data(file_path)
            print(f"   ✓ Fichier trouvé : {file_path}")
            break
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"   ⚠️  Erreur avec {file_path}: {e}")
            continue
    
    if prices is None:
        print("\n❌ Impossible de charger les données.")
        print("   Fichiers tentés :")
        for fp in file_paths:
            print(f"     - {fp}")
        print(f"\n   Répertoire courant : {current_dir}")
        print("   Veuillez vérifier que le fichier Excel existe dans le répertoire courant.")
        exit(1)
    
    print()
    
    # 2. Simulations avec différents paramètres
    
    # Test 1 : Différents floor levels
    print("🔹 Test 1 : Floor Levels (80%, 85%, 90%, 95%)")
    print("-" * 60)
    results_floor = {}
    floor_levels = [0.80, 0.85, 0.90, 0.95]
    
    for floor in floor_levels:
        name = f"Floor {int(floor*100)}%"
        results = cppi_strategy(prices, floor_level=floor, multiplier=3, W0=100, rf=0.0, rebalance_freq='D')
        results_floor[name] = results
        print(f"\n{name}:")
        print(results.tail(10))
        print(f"  Richesse finale : {results['wealth'].iloc[-1]:.2f}")
        print(f"  Poids risqué moyen : {results['risky_weight'].mean():.2%}")
    
    print("\n" + "=" * 60)
    
    # Test 2 : Différents multipliers
    print("\n🔹 Test 2 : Multipliers (2, 3, 4, 5)")
    print("-" * 60)
    results_mult = {}
    multipliers = [2, 3, 4, 5]
    
    for mult in multipliers:
        name = f"Multiplier {mult}"
        results = cppi_strategy(prices, floor_level=0.90, multiplier=mult, W0=100, rf=0.0, rebalance_freq='D')
        results_mult[name] = results
        print(f"\n{name}:")
        print(results.tail(10))
        print(f"  Richesse finale : {results['wealth'].iloc[-1]:.2f}")
        print(f"  Poids risqué moyen : {results['risky_weight'].mean():.2%}")
    
    print("\n" + "=" * 60)
    
    # Test 3 : Différentes fréquences
    print("\n🔹 Test 3 : Fréquences (D, W, M)")
    print("-" * 60)
    results_freq = {}
    frequencies = ['D', 'W', 'M']
    freq_names = {'D': 'Daily', 'W': 'Weekly', 'M': 'Monthly'}
    
    for freq in frequencies:
        name = freq_names[freq]
        results = cppi_strategy(prices, floor_level=0.90, multiplier=3, W0=100, rf=0.0, rebalance_freq=freq)
        results_freq[name] = results
        print(f"\n{name}:")
        print(results.tail(10))
        print(f"  Richesse finale : {results['wealth'].iloc[-1]:.2f}")
        print(f"  Poids risqué moyen : {results['risky_weight'].mean():.2%}")
    
    print("\n" + "=" * 60)
    
    # 3. Afficher les graphiques
    print("\n📈 Génération des graphiques...")
    print()
    
    plot_results(results_floor, "Floor Levels")
    plot_results(results_mult, "Multipliers")
    plot_results(results_freq, "Rebalancing Frequencies")
    
    print("\n✅ Simulation terminée !")

