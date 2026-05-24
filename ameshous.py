import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('D:/AmesHousing.csv')

output_dir = 'D:/output'
os.makedirs(output_dir, exist_ok=True)

df_clean = df.copy()

none_cols = ['Alley', 'Pool QC', 'Fence', 'Misc Feature', 'Bsmt Qual', 'Bsmt Cond',
             'Bsmt Exposure', 'BsmtFin Type 1', 'BsmtFin Type 2', 'Fireplace Qu',
             'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond',
             'Mas Vnr Type', 'Electrical']

for col in none_cols:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna('None')

zero_cols = ['Bsmt Full Bath', 'Bsmt Half Bath', 'BsmtFin SF 1', 'BsmtFin SF 2',
             'Bsmt Unf SF', 'Total Bsmt SF', 'Garage Yr Blt', 'Garage Cars',
             'Garage Area', 'Mas Vnr Area']

for col in zero_cols:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna(0)

df_clean['Lot Frontage'] = df_clean.groupby('Neighborhood')['Lot Frontage'].transform(
    lambda x: x.fillna(x.median())
)
df_clean['Lot Frontage'] = df_clean['Lot Frontage'].fillna(df_clean['Lot Frontage'].median())

target = df_clean['SalePrice'].copy()
features = df_clean.drop(['SalePrice', 'Order', 'PID'], axis=1)

features_encoded = pd.get_dummies(features, columns=features.select_dtypes(include=['object']).columns.tolist(), drop_first=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features_encoded)

ridge = Ridge(alpha=1.0)
ridge.fit(X_scaled, target)

coef_df = pd.DataFrame({
    'Feature': features_encoded.columns,
    'Coefficient': ridge.coef_,
    'Abs_Coefficient': np.abs(ridge.coef_)
}).sort_values('Abs_Coefficient', ascending=False)

top10 = coef_df.head(10)

plt.figure(figsize=(12, 6))
colors = ['#2E86AB' if c > 0 else '#E94F37' for c in top10['Coefficient']]
plt.barh(range(len(top10)), top10['Coefficient'], color=colors)
plt.yticks(range(len(top10)), top10['Feature'])
plt.xlabel('Коэффициент Ridge')
plt.title('Топ-10 признаков по модулю коэффициента (Ridge Regression)')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f'{output_dir}/ridge_top10.png', dpi=150, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

ax1 = axes[0, 0]
ax1.scatter(df_clean['Gr Liv Area'], df_clean['SalePrice'], alpha=0.5, s=20, c='#2E86AB')
ax1.set_xlabel('Gr Liv Area (кв. футы)')
ax1.set_ylabel('SalePrice ($)')
ax1.set_title('Зависимость цены от жилой площади')

z_scores = np.abs(stats.zscore(df_clean[['Gr Liv Area', 'SalePrice']]))
z_outliers = (z_scores > 3).any(axis=1)

ax2 = axes[0, 1]
ax2.scatter(df_clean[~z_outliers]['Gr Liv Area'], df_clean[~z_outliers]['SalePrice'],
           alpha=0.5, s=20, c='#2E86AB', label='Нормальные')
ax2.scatter(df_clean[z_outliers]['Gr Liv Area'], df_clean[z_outliers]['SalePrice'],
           alpha=0.8, s=40, c='#E94F37', label=f'Z-score аномалии ({z_outliers.sum()})')
ax2.set_xlabel('Gr Liv Area')
ax2.set_ylabel('SalePrice')
ax2.set_title('Аномалии по Z-score')
ax2.legend()

Q1 = df_clean[['Gr Liv Area', 'SalePrice']].quantile(0.25)
Q3 = df_clean[['Gr Liv Area', 'SalePrice']].quantile(0.75)
IQR = Q3 - Q1
iqr_outliers = ((df_clean[['Gr Liv Area', 'SalePrice']] < (Q1 - 1.5 * IQR)) |
                (df_clean[['Gr Liv Area', 'SalePrice']] > (Q3 + 1.5 * IQR))).any(axis=1)

ax3 = axes[1, 0]
ax3.scatter(df_clean[~iqr_outliers]['Gr Liv Area'], df_clean[~iqr_outliers]['SalePrice'],
           alpha=0.5, s=20, c='#2E86AB', label='Нормальные')
ax3.scatter(df_clean[iqr_outliers]['Gr Liv Area'], df_clean[iqr_outliers]['SalePrice'],
           alpha=0.8, s=40, c='#E94F37', label=f'IQR аномалии ({iqr_outliers.sum()})')
ax3.set_xlabel('Gr Liv Area')
ax3.set_ylabel('SalePrice')
ax3.set_title('Аномалии по IQR')
ax3.legend()

iso_forest = IsolationForest(contamination=0.05, random_state=42)
iso_labels = iso_forest.fit_predict(df_clean[['Gr Liv Area', 'SalePrice']])
iso_outliers = iso_labels == -1

ax4 = axes[1, 1]
ax4.scatter(df_clean[~iso_outliers]['Gr Liv Area'], df_clean[~iso_outliers]['SalePrice'],
           alpha=0.5, s=20, c='#2E86AB', label='Нормальные')
ax4.scatter(df_clean[iso_outliers]['Gr Liv Area'], df_clean[iso_outliers]['SalePrice'],
           alpha=0.8, s=40, c='#E94F37', label=f'IF аномалии ({iso_outliers.sum()})')
ax4.set_xlabel('Gr Liv Area')
ax4.set_ylabel('SalePrice')
ax4.set_title('Аномалии по Isolation Forest')
ax4.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/anomalies_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

def evaluate_model(X, y, name):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_train)
    pred_train = ridge.predict(X_train_s)
    pred_test = ridge.predict(X_test_s)
    return {
        'name': name,
        'train_rmse': np.sqrt(mean_squared_error(y_train, pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, pred_test)),
        'train_r2': r2_score(y_train, pred_train),
        'test_r2': r2_score(y_test, pred_test),
        'n_samples': len(y)
    }

results_before = evaluate_model(features_encoded, target, 'До удаления')
results_after_z = evaluate_model(features_encoded[~z_outliers], target[~z_outliers], 'После Z-score')
results_after_iqr = evaluate_model(features_encoded[~iqr_outliers], target[~iqr_outliers], 'После IQR')
results_after_iso = evaluate_model(features_encoded[~iso_outliers], target[~iso_outliers], 'После Isolation Forest')

comparison = pd.DataFrame([results_before, results_after_z, results_after_iqr, results_after_iso])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax1 = axes[0]
x_pos = np.arange(len(comparison))
width = 0.35
ax1.bar(x_pos - width/2, comparison['train_r2'], width, label='Train R²', color='#2E86AB')
ax1.bar(x_pos + width/2, comparison['test_r2'], width, label='Test R²', color='#A23B72')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(['До', 'Z-score', 'IQR', 'IF'])
ax1.set_ylabel('R²')
ax1.set_title('R² до и после удаления аномалий')
ax1.legend()
ax1.set_ylim(0.85, 1.0)

ax2 = axes[1]
ax2.bar(x_pos - width/2, comparison['train_rmse'], width, label='Train RMSE', color='#2E86AB')
ax2.bar(x_pos + width/2, comparison['test_rmse'], width, label='Test RMSE', color='#A23B72')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(['До', 'Z-score', 'IQR', 'IF'])
ax2.set_ylabel('RMSE ($)')
ax2.set_title('RMSE до и после удаления аномалий')
ax2.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/regression_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

def classify_segment(row):
    if (row['Overall Qual'] >= 9 and row['Gr Liv Area'] >= 2000) or \
       (row['Neighborhood'] in ['NridgHt', 'StoneBr', 'NoRidge'] and row['Overall Qual'] >= 8):
        return 'Элитные'
    elif (row['Overall Qual'] >= 7 and row['Year Built'] >= 1990) or \
         (row['Gr Liv Area'] >= 1500 and row['Overall Qual'] >= 6):
        return 'Средний+ (новые)'
    elif row['Overall Qual'] >= 5 and row['Gr Liv Area'] >= 1000:
        return 'Средний (стандарт)'
    elif row['Overall Qual'] <= 5 or row['Gr Liv Area'] < 1000:
        return 'Эконом'
    else:
        return 'Прочие'

df_clean['Segment'] = df_clean.apply(classify_segment, axis=1)

segment_stats = df_clean.groupby('Segment').agg({
    'SalePrice': ['count', 'mean', 'median', 'std'],
    'Gr Liv Area': 'mean',
    'Overall Qual': 'mean',
    'Year Built': 'mean'
}).round(2)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

ax1 = axes[0, 0]
segment_counts = df_clean['Segment'].value_counts()
colors_seg = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']
ax1.pie(segment_counts.values, labels=segment_counts.index,
        autopct='%1.1f%%', colors=colors_seg[:len(segment_counts)])
ax1.set_title('Распределение по сегментам')

ax2 = axes[0, 1]
df_clean.boxplot(column='SalePrice', by='Segment', ax=ax2)
ax2.set_title('Распределение цен по сегментам')
ax2.set_xlabel('Сегмент')
ax2.set_ylabel('SalePrice ($)')

ax3 = axes[1, 0]
segment_means = df_clean.groupby('Segment')[['Gr Liv Area', 'Overall Qual', 'Year Built']].mean()
segment_means_norm = (segment_means - segment_means.min()) / (segment_means.max() - segment_means.min())
segment_means_norm.plot(kind='bar', ax=ax3, color=['#2E86AB', '#A23B72', '#F18F01'])
ax3.set_title('Нормализованные средние характеристики по сегментам')
ax3.set_ylabel('Нормализованное значение')
ax3.legend(['Площадь', 'Качество', 'Год постройки'])
ax3.tick_params(axis='x', rotation=45)

ax4 = axes[1, 1]
for i, segment in enumerate(segment_counts.index):
    subset = df_clean[df_clean['Segment'] == segment]
    ax4.scatter(subset['Gr Liv Area'], subset['SalePrice'],
             alpha=0.6, s=20, label=segment, color=colors_seg[i])
ax4.set_xlabel('Gr Liv Area')
ax4.set_ylabel('SalePrice')
ax4.set_title('Сегменты на плоскости площадь-цена')
ax4.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/segmentation.png', dpi=150, bbox_inches='tight')
plt.show()

numeric_features = features_encoded.select_dtypes(include=[np.number])

scaler_pca = StandardScaler()
X_numeric_scaled = scaler_pca.fit_transform(numeric_features)

pca = PCA()
X_pca = pca.fit_transform(X_numeric_scaled)

cumsum_var = np.cumsum(pca.explained_variance_ratio_)
n_components_95 = np.argmax(cumsum_var >= 0.95) + 1

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
ax1.plot(range(1, 21), pca.explained_variance_ratio_[:20], 'o-', color='#2E86AB', label='Индивидуальная')
ax1.plot(range(1, 21), cumsum_var[:20], 's-', color='#A23B72', label='Кумулятивная')
ax1.axhline(y=0.95, color='#E94F37', linestyle='--', label='95%')
ax1.axvline(x=n_components_95, color='#E94F37', linestyle='--')
ax1.set_xlabel('Компонента')
ax1.set_ylabel('Доля дисперсии')
ax1.set_title('PCA: Объясненная дисперсия')
ax1.legend()
ax1.set_xlim(1, 20)

ax2 = axes[1]
scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=target, cmap='viridis', alpha=0.6, s=20)
ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax2.set_title('PCA: Первые 2 компоненты')
plt.colorbar(scatter, ax=ax2, label='SalePrice')

plt.tight_layout()
plt.savefig(f'{output_dir}/pca_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

X_pca_reduced = X_pca[:, :n_components_95]

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca_reduced, target, test_size=0.2, random_state=42)

ridge_pca = Ridge(alpha=1.0)
ridge_pca.fit(X_train_pca, y_train_pca)

pred_train_pca = ridge_pca.predict(X_train_pca)
pred_test_pca = ridge_pca.predict(X_test_pca)

df_clean['House_Age'] = df_clean['Yr Sold'] - df_clean['Year Built']
df_clean['Years_Since_Remod'] = df_clean['Yr Sold'] - df_clean['Year Remod/Add']

yearly_stats = df_clean.groupby('Yr Sold').agg({
    'SalePrice': ['count', 'mean', 'median'],
    'House_Age': 'mean'
}).round(2)

monthly_stats = df_clean.groupby('Mo Sold').agg({
    'SalePrice': ['count', 'mean', 'median']
}).round(2)

season_map = {12: 'Зима', 1: 'Зима', 2: 'Зима',
              3: 'Весна', 4: 'Весна', 5: 'Весна',
              6: 'Лето', 7: 'Лето', 8: 'Лето',
              9: 'Осень', 10: 'Осень', 11: 'Осень'}
df_clean['Season'] = df_clean['Mo Sold'].map(season_map)

season_stats = df_clean.groupby('Season').agg({
    'SalePrice': ['count', 'mean', 'median', 'std']
}).round(2)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

ax1 = axes[0, 0]
years = yearly_stats.index
ax1.plot(years, yearly_stats[('SalePrice', 'mean')], 'o-', color='#2E86AB', linewidth=2, markersize=8, label='Средняя')
ax1.plot(years, yearly_stats[('SalePrice', 'median')], 's--', color='#A23B72', linewidth=2, markersize=8, label='Медиана')
ax1.axvline(x=2008, color='#E94F37', linestyle='--', alpha=0.7, label='Кризис 2008')
ax1.set_xlabel('Год')
ax1.set_ylabel('Цена ($)')
ax1.set_title('Динамика цен по годам')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = axes[0, 1]
months = monthly_stats.index
ax2.bar(months, monthly_stats[('SalePrice', 'mean')], color='#2E86AB', alpha=0.7)
ax2.set_xlabel('Месяц')
ax2.set_ylabel('Средняя цена ($)')
ax2.set_title('Средняя цена по месяцам')
ax2.set_xticks(months)

ax3 = axes[1, 0]
season_order = ['Зима', 'Весна', 'Лето', 'Осень']
season_prices = [season_stats.loc[s, ('SalePrice', 'mean')] for s in season_order]
season_counts = [season_stats.loc[s, ('SalePrice', 'count')] for s in season_order]

x_pos = np.arange(len(season_order))
ax3_twin = ax3.twinx()
bars = ax3.bar(x_pos, season_prices, color=['#A23B72', '#2E86AB', '#F18F01', '#C73E1D'], alpha=0.7)
ax3_twin.plot(x_pos, season_counts, 'o-', color='black', linewidth=2, markersize=8, label='Кол-во продаж')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(season_order)
ax3.set_ylabel('Средняя цена ($)', color='black')
ax3_twin.set_ylabel('Количество продаж', color='black')
ax3.set_title('Сезонность: цены и объемы')

ax4 = axes[1, 1]
ax4.scatter(df_clean['House_Age'], df_clean['SalePrice'], alpha=0.3, s=15, c='#2E86AB')
ax4.set_xlabel('Возраст дома (лет)')
ax4.set_ylabel('SalePrice ($)')
ax4.set_title('Возраст дома vs Цена')

z = np.polyfit(df_clean['House_Age'], df_clean['SalePrice'], 1)
p = np.poly1d(z)
ax4.plot(df_clean['House_Age'].sort_values(), p(df_clean['House_Age'].sort_values()),
         "r--", alpha=0.8, linewidth=2, label=f'Тренд: {z[0]:.0f}$/год')
ax4.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/price_dynamics.png', dpi=150, bbox_inches='tight')
plt.show()

price_2007 = df_clean[df_clean['Yr Sold'] == 2007]['SalePrice']
price_2008 = df_clean[df_clean['Yr Sold'] == 2008]['SalePrice']
price_2010 = df_clean[df_clean['Yr Sold'] == 2010]['SalePrice']

t_stat, p_value = stats.ttest_ind(price_2007, price_2008)
t_stat2, p_value2 = stats.ttest_ind(price_2007, price_2010)

spring = df_clean[df_clean['Season'] == 'Весна']['SalePrice']
summer = df_clean[df_clean['Season'] == 'Лето']['SalePrice']
autumn = df_clean[df_clean['Season'] == 'Осень']['SalePrice']
winter = df_clean[df_clean['Season'] == 'Зима']['SalePrice']

f_stat, p_val_season = stats.f_oneway(spring, summer, autumn, winter)

corr_age, p_age = stats.pearsonr(df_clean['House_Age'], df_clean['SalePrice'])
corr_remod, p_remod = stats.pearsonr(df_clean['Years_Since_Remod'], df_clean['SalePrice'])

print("=" * 60)
print("РЕЗУЛЬТАТЫ АНАЛИЗА AMES HOUSING")
print("=" * 60)

print("\n--- Топ-10 признаков (Ridge) ---")
print(top10[['Feature', 'Coefficient']].to_string(index=False))

print("\n--- Сравнение моделей ---")
print(comparison[['name', 'test_r2', 'test_rmse', 'n_samples']].to_string(index=False))

print(f"\n--- PCA ---")
print(f"Компонент для 95% дисперсии: {n_components_95}")
print(f"R² на PCA (test): {r2_score(y_test_pca, pred_test_pca):.4f}")

print("\n--- Сегментация ---")
print(segment_stats.to_string())

print("\n--- Статистические тесты ---")
print(f"2007 vs 2008: t={t_stat:.2f}, p={p_value:.4f}")
print(f"2007 vs 2010: t={t_stat2:.2f}, p={p_value2:.4f}")
print(f"Сезоны (ANOVA): F={f_stat:.2f}, p={p_val_season:.4f}")
print(f"Возраст vs Цена: r={corr_age:.3f}, p={p_age:.4f}")
print(f"Ремонт vs Цена: r={corr_remod:.3f}, p={p_remod:.4f}")


df_clean.to_csv(f'{output_dir}/AmesHousing_cleaned.csv', index=False)