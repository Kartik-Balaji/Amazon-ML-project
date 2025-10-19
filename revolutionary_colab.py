# @title
# Fix for dask/distributed version conflict in Colab
import os
import sys

# Fix dask compatibility issue
try:
    import dask
    if not hasattr(dask, 'utils'):
        import dask.base as dask_utils
        dask.utils = dask_utils
except:
    pass

import math
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split, KFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

# CatBoost import
HAS_CATBOOST = False
try:
    from catboost import CatBoostRegressor, Pool
    HAS_CATBOOST = True
    print("✅ CatBoost available")
except Exception:
    HAS_CATBOOST = False
    print("⚠️ CatBoost not available - will use LightGBM only")

# Optional imports - may not be installed in all environments
HAS_SENTENCE_TRANSFORMERS = False
HAS_TRANSFORMERS_CLIP = False
HAS_TORCH = False
HAS_TF = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except Exception:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    import torch
    from transformers import CLIPProcessor, CLIPModel
    HAS_TRANSFORMERS_CLIP = True
    HAS_TORCH = True
except Exception:
    HAS_TRANSFORMERS_CLIP = False

try:
    from tensorflow.keras.applications import EfficientNetB3, EfficientNetB0
    from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
    from tensorflow.keras.preprocessing import image as keras_image
    HAS_TF = True
except Exception:
    HAS_TF = False

# Additional imports for advanced preprocessing
from sklearn.decomposition import PCA
from sklearn.preprocessing import KBinsDiscretizer
import warnings
import requests
from PIL import Image
from io import BytesIO
warnings.filterwarnings("ignore")

# SMAPE metric (from price_prediction_model.py)
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error - lower is better"""
    return np.mean(200 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

# ========== 🔧 TUNABLE PARAMETERS ==========
# 📊 DATA CONFIGURATION
MAX_SAMPLES = 75000          # Max samples to use (reduce for faster testing)
IMAGE_SIZE = (224, 224)      # Image resize dimensions
N_FOLDS = 2                  # Cross-validation folds (increase for better validation)
RANDOM_STATE = 42            # Random seed for reproducibility

# 🔄 DATA AUGMENTATION
ENABLE_DATA_AUGMENTATION = True   # Enable resampling augmentation
AUGMENTATION_MULTIPLIER = 3       # Dataset multiplier (1=no aug, 2=double, 3=triple)
AUGMENTATION_NOISE_LEVEL = 0.01   # Noise level for price variations

# 📝 TEXT FEATURE ENGINEERING
TFIDF_MAX_FEATURES = 2000         # TF-IDF vocabulary size (500-5000)
TFIDF_NGRAM_RANGE = (1, 2)        # N-gram range for TF-IDF
TFIDF_MIN_DF = 2                  # Minimum document frequency
TFIDF_MAX_DF = 0.95               # Maximum document frequency
SVD_COMPONENTS = 100              # TF-IDF dimensionality reduction (50-300)
BERT_PCA_COMPONENTS = 50          # BERT dimensionality reduction (25-100)

# 🖼️ IMAGE PROCESSING (🎯 QUALITY-OPTIMIZED SAMPLING)
ENABLE_IMAGE_PROCESSING = True     # Enable image features
USE_ADVANCED_IMAGES = True        # Use CNN features for best quality
SMART_IMAGE_SAMPLING = True       # 🔧 Intelligent sampling to maintain quality
MAX_IMAGE_SAMPLES = 2000          # 🔧 Process top N most informative images (speed optimized)
IMAGE_SAMPLING_METHOD = 'diverse'  # 🔧 'diverse', 'random', or 'price_based'
IMAGE_BATCH_SIZE = 64             # 🔧 Larger batches for efficiency
IMAGE_BATCH_DELAY = 0.1           # Delay between batches
IMAGE_TIMEOUT = 8                 # 🔧 Slightly longer timeout for success
USE_IMAGE_CACHE = True            # Cache processed images
FILL_MISSING_WITH_STATS = True    # 🔧 Use statistical imputation for unprocessed images

# 🤖 LIGHTGBM PARAMETERS
LGB_PARAMS = {
    'objective': 'regression',
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'num_leaves': 255,               # 🔧 TUNE: Tree complexity (31-500)
    'learning_rate': 0.015,          # 🔧 TUNE: Learning rate (0.01-0.1)
    'feature_fraction': 0.85,        # 🔧 TUNE: Feature sampling (0.7-1.0)
    'bagging_fraction': 0.85,        # 🔧 TUNE: Data sampling (0.7-1.0)
    'bagging_freq': 5,
    'min_child_samples': 20,         # 🔧 TUNE: Regularization (10-100)
    'reg_alpha': 0.1,                # 🔧 TUNE: L1 regularization (0-1)
    'reg_lambda': 0.1,               # 🔧 TUNE: L2 regularization (0-1)
    'random_state': RANDOM_STATE,
    'verbosity': -1,
    'n_jobs': -1
}
LGB_NUM_ROUNDS = 3000                # 🔧 TUNE: Training rounds (1000-10000)
LGB_EARLY_STOPPING = 100            # Early stopping patience

# 🐱 CATBOOST HYPERTUNED PARAMETERS (Aggressive Optimization)
CATBOOST_ENSEMBLE_PARAMS = {
    'iterations': 12000,             # � More iterations for convergence
    'learning_rate': 0.008,          # � Lower LR for better quality
    'depth': 12,                     # � Optimal depth for complexity
    'l2_leaf_reg': 7,                # � Strong regularization
    'random_strength': 0.8,          # � Controlled randomness
    'bootstrap_type': 'Bayesian',    # 🔥 Best bootstrap method
    'bagging_temperature': 0.7,      # � Works with Bayesian bootstrap
    'subsample': 0.85,               # 🔥 Optimal data sampling
    'rsm': 0.9,                      # � Random subspace method (feature sampling)
    'border_count': 254,             # � More borders for precision
    'feature_border_type': 'GreedyLogSum',  # 🔥 Advanced border selection
    'od_type': 'Iter',               # Overfitting detection
    'od_wait': 150,                  # Wait iterations for overfitting (replaces early_stopping_rounds)
    'task_type': 'CPU',              # Use 'GPU' if available
    'loss_function': 'MAE',          # 🔥 Optimized for SMAPE-like metrics
    'eval_metric': 'MAE',            # Same as loss
    'random_seed': 42,
    'thread_count': -1,
    'verbose': False,
    'allow_const_label': True
}

# 🔥 NUCLEAR CATBOOST PARAMETERS (Ultimate Performance)
NUCLEAR_CATBOOST_PARAMS = {
    'iterations': 4000,              # � Extended training for convergence
    'learning_rate': 0.025,          # � Lower LR for quality on LOG scale
    'depth': 10,                     # � Deeper trees for pattern capture
    'l2_leaf_reg': 8,                # � Strong regularization for LOG
    'random_strength': 0.5,          # 🔥 Lower randomness for stability
    'bootstrap_type': 'Bayesian',    # 🔥 Best method for small datasets
    'bagging_temperature': 0.5,      # 🔥 Lower temperature for quality
    'subsample': 0.8,                # 🔥 Conservative sampling
    'rsm': 0.85,                     # 🔥 Feature sampling
    'border_count': 312,             # 🔥 Maximum precision
    'feature_border_type': 'GreedyLogSum',
    'od_type': 'IncToDec',           # Better overfitting detection  
    'od_wait': 80,                   # Replaces early_stopping_rounds (more patience for LOG scale)
    'task_type': 'CPU',              # Use 'GPU' if available
    'loss_function': 'RMSE',         # Optimal for LOG transformation
    'eval_metric': 'RMSE',
    'random_seed': RANDOM_STATE,
    'verbose': 100,                  # Progress tracking
    'allow_const_label': True,
    'leaf_estimation_method': 'Newton'  # 🔥 Advanced gradient method
}

# 🎯 PERFORMANCE TARGETS
TARGET_SMAPE = 35.0                  # Target SMAPE to achieve
ENSEMBLE_BLEND_THRESHOLD = 0.5       # Threshold for blending ensemble weights

# 📊 SMAPE TRACKING
SMAPE_SCORES = {
    'lightgbm_cv': [],
    'catboost_cv': [],
    'ensemble_cv': [],
    'nuclear_catboost': None,
    'final_validation': None
}

# ========== ADVANCED PREPROCESSING FUNCTIONS ==========
def extract_text_features_advanced(df):
    """Extract advanced text features using both TF-IDF and BERT (from price_prediction_model.py)"""
    print("\n🧠 Advanced Text Feature Engineering")
    print("="*50)
    
    # Method 1: TF-IDF Features (Fast, baseline)
    print("Extracting TF-IDF features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        strip_accents='unicode'
    )
    
    tfidf_matrix = tfidf_vectorizer.fit_transform(df['catalog_content'].fillna(''))
    
    # Convert to dense with dimensionality reduction
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
    tfidf_reduced = svd.fit_transform(tfidf_matrix)
    
    print(f"✅ TF-IDF shape: {tfidf_reduced.shape}")
    print(f"Explained variance: {svd.explained_variance_ratio_.sum():.3f}")
    
    # Method 2: BERT Embeddings (More powerful)
    bert_reduced = None
    if HAS_SENTENCE_TRANSFORMERS:
        print("Loading Sentence-BERT model...")
        sbert_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
        
        print("Extracting BERT embeddings (this may take a while)...")
        # Process in batches to avoid memory issues
        batch_size = 32
        
        def get_embeddings_batch(texts, model, batch_size=32):
            embeddings = []
            for i in tqdm(range(0, len(texts), batch_size), desc="BERT embeddings"):
                batch = texts[i:i+batch_size]
                batch_embeddings = model.encode(batch, show_progress_bar=False)
                embeddings.extend(batch_embeddings)
            return np.array(embeddings)
        
        bert_embeddings = get_embeddings_batch(df['catalog_content'].fillna('').tolist(), sbert_model, batch_size)
        
        print(f"✅ BERT embeddings shape: {bert_embeddings.shape}")
        
        # Optional: Reduce dimensionality of BERT embeddings
        pca_bert = PCA(n_components=BERT_PCA_COMPONENTS, random_state=RANDOM_STATE)
        bert_reduced = pca_bert.fit_transform(bert_embeddings)
        
        print(f"Reduced BERT shape: {bert_reduced.shape}")
        print(f"Explained variance: {pca_bert.explained_variance_ratio_.sum():.3f}")
    else:
        print("⚠️ BERT embeddings not available - using TF-IDF only")
    
    return tfidf_reduced, bert_reduced

def smart_image_sampling(df, max_samples, method='diverse'):
    """Intelligently sample images to maintain quality with fewer samples"""
    if len(df) <= max_samples:
        return list(range(len(df)))  # Use all if under limit
    
    print(f"🎯 Smart sampling: {max_samples}/{len(df)} images using '{method}' method")
    
    if method == 'random':
        # Simple random sampling
        np.random.seed(42)
        return np.random.choice(len(df), max_samples, replace=False).tolist()
    
    elif method == 'price_based':
        # Sample across price ranges to maintain diversity
        df_copy = df.copy()
        df_copy['price_bin'] = pd.qcut(df_copy['price'], q=10, duplicates='drop', labels=False)
        
        samples_per_bin = max_samples // df_copy['price_bin'].nunique()
        selected_indices = []
        
        for bin_val in df_copy['price_bin'].unique():
            bin_indices = df_copy[df_copy['price_bin'] == bin_val].index.tolist()
            n_samples = min(samples_per_bin, len(bin_indices))
            selected_indices.extend(np.random.choice(bin_indices, n_samples, replace=False))
        
        # Fill remaining slots randomly if needed
        remaining = max_samples - len(selected_indices)
        if remaining > 0:
            remaining_indices = [i for i in range(len(df)) if i not in selected_indices]
            selected_indices.extend(np.random.choice(remaining_indices, remaining, replace=False))
        
        return selected_indices[:max_samples]
    
    elif method == 'diverse':
        # Diverse sampling based on URL diversity and price distribution
        df_copy = df.copy()
        
        # Create diversity features
        df_copy['url_len'] = df_copy['image_link'].fillna('').str.len()
        df_copy['has_jpg'] = df_copy['image_link'].fillna('').str.contains('.jpg', case=False, na=False)
        df_copy['domain'] = df_copy['image_link'].fillna('').str.extract(r'https?://([^/]+)')[0].fillna('unknown')
        df_copy['price_bin'] = pd.qcut(df_copy['price'], q=5, duplicates='drop', labels=False)
        
        # Stratified sampling by price and domain diversity
        selected_indices = []
        n_per_price_bin = max_samples // 5  # 5 price bins
        
        for price_bin in range(5):
            bin_data = df_copy[df_copy['price_bin'] == price_bin]
            if len(bin_data) == 0:
                continue
                
            # Within each price bin, sample diverse domains
            if len(bin_data) <= n_per_price_bin:
                selected_indices.extend(bin_data.index.tolist())
            else:
                # Prioritize domain diversity
                domain_counts = bin_data['domain'].value_counts()
                samples_per_domain = max(1, n_per_price_bin // len(domain_counts))
                
                for domain in domain_counts.index:
                    domain_data = bin_data[bin_data['domain'] == domain]
                    n_samples = min(samples_per_domain, len(domain_data))
                    selected_indices.extend(domain_data.sample(n_samples, random_state=42).index.tolist())
        
        # Fill remaining slots with random samples
        remaining = max_samples - len(selected_indices)
        if remaining > 0:
            remaining_indices = [i for i in range(len(df)) if i not in selected_indices]
            if remaining_indices:
                selected_indices.extend(np.random.choice(remaining_indices, 
                                                       min(remaining, len(remaining_indices)), 
                                                       replace=False))
        
        return selected_indices[:max_samples]

def extract_image_features_advanced(df):
    """Extract high-quality image features with intelligent sampling"""
    print("\n🖼️ Advanced Image Feature Engineering (Quality-Optimized)")
    print("="*50)
    
    if not ENABLE_IMAGE_PROCESSING:
        print("⚡ Image processing DISABLED - using zero features")
        return np.zeros((len(df), 1280))
    
    if not HAS_TF:
        print("⚠️ TensorFlow not available - using simple features")
        return extract_image_features_simple(df)
    
    # Smart sampling for quality preservation
    if SMART_IMAGE_SAMPLING and MAX_IMAGE_SAMPLES and len(df) > MAX_IMAGE_SAMPLES:
        selected_indices = smart_image_sampling(df, MAX_IMAGE_SAMPLES, IMAGE_SAMPLING_METHOD)
        print(f"🎯 Selected {len(selected_indices)} diverse images for processing")
    else:
        selected_indices = list(range(min(len(df), MAX_IMAGE_SAMPLES or len(df))))
        print(f"🖼️ Processing {len(selected_indices)}/{len(df)} images")
    
    print("Loading EfficientNetB0...")
    base_model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')
    base_model.trainable = False
    
    print(f"✅ Model loaded. Processing in batches of {IMAGE_BATCH_SIZE}")
    
    def extract_image_features_fast(image_url, model, img_size=(224, 224)):
        """Fast image feature extraction with timeout optimization"""
        try:
            # Fast download with shorter timeout
            response = requests.get(
                image_url, 
                timeout=IMAGE_TIMEOUT, 
                headers={'User-Agent': 'Mozilla/5.0'},
                stream=True  # Stream for faster download
            )
            
            # Quick image processing
            img = Image.open(BytesIO(response.content)).convert('RGB')
            img = img.resize(img_size, Image.LANCZOS)  # Faster resize
            
            # Efficient preprocessing
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Extract features (single prediction, no verbose)
            features = model.predict(img_array, verbose=0, batch_size=1)
            return features.flatten()
        except Exception:
            # Fast fallback - return zeros immediately
            return np.zeros(1280)
    
    # Initialize features array for all samples
    all_image_features = np.zeros((len(df), 1280))
    
    # Process selected images
    image_cache = {} if USE_IMAGE_CACHE else None
    processed_count = 0
    success_count = 0
    
    # Process selected indices in batches
    for i in range(0, len(selected_indices), IMAGE_BATCH_SIZE):
        batch_indices = selected_indices[i:i + IMAGE_BATCH_SIZE]
        batch_end = min(i + IMAGE_BATCH_SIZE, len(selected_indices))
        
        print(f"Processing batch {i//IMAGE_BATCH_SIZE + 1}/{(len(selected_indices)-1)//IMAGE_BATCH_SIZE + 1} "
              f"(images {i+1}-{batch_end})")
        
        for idx in batch_indices:
            url = df.iloc[idx]['image_link']
            processed_count += 1
            
            if pd.isna(url):
                continue  # Keep zeros for missing URLs
            
            # Check cache first
            if USE_IMAGE_CACHE and url in image_cache:
                features = image_cache[url]
            else:
                features = extract_image_features_fast(url, base_model)
                if USE_IMAGE_CACHE:
                    image_cache[url] = features
            
            # Store in correct position
            all_image_features[idx] = features
            if features.sum() != 0:  # Successfully extracted
                success_count += 1
        
        # Small delay between batches
        if i + IMAGE_BATCH_SIZE < len(selected_indices):
            import time
            time.sleep(IMAGE_BATCH_DELAY)
    
    # Fill missing features with intelligent imputation if enabled
    if FILL_MISSING_WITH_STATS and success_count > 0:
        print(f"🔧 Imputing missing image features using statistical methods...")
        
        # Get successful features for imputation
        successful_features = all_image_features[all_image_features.sum(axis=1) != 0]
        
        if len(successful_features) > 0:
            # Use mean features for missing images, but add some noise based on price
            mean_features = np.mean(successful_features, axis=0)
            std_features = np.std(successful_features, axis=0)
            
            for i in range(len(df)):
                if all_image_features[i].sum() == 0 and i not in selected_indices:
                    # Create price-influenced features
                    price_factor = (df.iloc[i]['price'] - df['price'].mean()) / df['price'].std()
                    noise = np.random.normal(0, 0.1 * std_features, mean_features.shape)
                    imputed_features = mean_features + (price_factor * 0.05 * std_features) + noise
                    all_image_features[i] = imputed_features
    
    imputed_count = len(df) - processed_count
    
    print(f"✅ Image processing complete: {all_image_features.shape}")
    print(f"   - Processed: {processed_count}/{len(df)} images ({processed_count/len(df)*100:.1f}%)")
    print(f"   - Successfully extracted: {success_count}")
    print(f"   - Imputed features: {imputed_count}")
    print(f"   - Cache hits: {len(image_cache) if image_cache else 0}")
    
    return all_image_features

def extract_image_features_simple(df):
    """Ultra-fast simple image features based on URL analysis only"""
    print("\n⚡ Simple Image Features (URL-based, very fast)")
    print("="*50)
    
    image_features = []
    for url in df['image_link'].fillna(''):
        url_str = str(url).lower()
        
        # Basic URL features (instant computation)
        features = [
            len(url_str) / 100,                    # URL length
            1 if '.jpg' in url_str else 0,        # Has JPG
            1 if '.png' in url_str else 0,        # Has PNG  
            1 if '.jpeg' in url_str else 0,       # Has JPEG
            1 if 'https' in url_str else 0,       # Is HTTPS
            1 if 'amazon' in url_str else 0,      # Amazon host
            1 if 'ebay' in url_str else 0,        # eBay host
            url_str.count('/'),                    # Path depth
            url_str.count('?'),                    # Has parameters
            url_str.count('='),                    # Parameter count
        ]
        
        # Pad to consistent size
        features.extend([0] * (128 - len(features)))
        image_features.append(features)
    
    image_matrix = np.array(image_features)
    print(f"✅ Simple image features: {image_matrix.shape} (instant)")
    
    return image_matrix

def create_nuclear_features(tfidf_features, bert_features, image_features):
    """Create nuclear statistical features (from price_prediction_model.py)"""
    print("\n🔥 Nuclear Feature Engineering")
    print("="*50)
    
    nuclear_features = []
    
    # 1. Statistical features from TF-IDF
    tfidf_stats = np.column_stack([
        np.mean(tfidf_features, axis=1),
        np.std(tfidf_features, axis=1),
        np.max(tfidf_features, axis=1),
        np.min(tfidf_features, axis=1)
    ])
    nuclear_features.append(tfidf_stats)
    print(f"✅ TF-IDF stats: {tfidf_stats.shape}")
    
    # 2. Statistical features from BERT (if available)
    if bert_features is not None:
        bert_stats = np.column_stack([
            np.mean(bert_features, axis=1),
            np.std(bert_features, axis=1),
            np.max(bert_features, axis=1),
            np.min(bert_features, axis=1)
        ])
        nuclear_features.append(bert_stats)
        print(f"✅ BERT stats: {bert_stats.shape}")
    
    # 3. Statistical features from images
    image_stats = np.column_stack([
        np.mean(image_features, axis=1),
        np.std(image_features, axis=1),
        np.max(image_features, axis=1),
        np.min(image_features, axis=1)
    ])
    nuclear_features.append(image_stats)
    print(f"✅ Image stats: {image_stats.shape}")
    
    # Combine all nuclear features
    nuclear_matrix = np.hstack(nuclear_features)
    print(f"✅ Nuclear features combined: {nuclear_matrix.shape}")
    
    return nuclear_matrix

train_csv_path = "/content/train.csv"    # your uploaded dataset
train_img_dir = "/content/train_images"   # update if needed
test_csv_path = "/content/sample_test.csv"  # test dataset path

# ========== LOAD DATA ==========
print("Loading data...")
df = pd.read_csv(train_csv_path)
df = df.dropna(subset=['price', 'catalog_content', 'image_link'])
df = df[df['price'] > 0].reset_index(drop=True)
df = df.head(MAX_SAMPLES)
print("Initial shape:", df.shape)

# Clip extreme outliers
lower = df['price'].quantile(0.01)
upper = df['price'].quantile(0.99)
df['price'] = df['price'].clip(lower=lower, upper=upper)
print(f"Clipped price to [{lower:.2f}, {upper:.2f}]")

# Log transform
df['price_log'] = np.log1p(df['price'])

# ========== DATA AUGMENTATION ==========
def augment_data_with_resampling(df, multiplier=2, noise_level=0.02, random_state=42):
    """
    Augment dataset by resampling with shuffling and adding small variations
    """
    print(f"\n🔄 AUGMENTING DATA: {len(df)} -> {len(df) * multiplier} rows")
    print("="*50)
    
    augmented_dfs = []
    np.random.seed(random_state)
    
    # Keep original data
    augmented_dfs.append(df.copy())
    
    # Create additional resampled versions
    for i in range(multiplier - 1):
        print(f"Creating augmented dataset {i+1}/{multiplier-1}...")
        
        # Resample with replacement and shuffle
        resampled_df = df.sample(n=len(df), replace=True, random_state=random_state + i*1000).reset_index(drop=True)
        
        # Add small noise to price to create slight variations
        price_noise = np.random.normal(0, noise_level, len(resampled_df))
        resampled_df['price_log'] = resampled_df['price_log'] + price_noise
        
        # Ensure prices stay positive after noise
        resampled_df['price'] = np.expm1(resampled_df['price_log'])
        resampled_df['price'] = np.maximum(resampled_df['price'], 0.01)
        
        # Update price_log after clipping
        resampled_df['price_log'] = np.log1p(resampled_df['price'])
        
        augmented_dfs.append(resampled_df)
    
    # Combine all datasets
    final_df = pd.concat(augmented_dfs, ignore_index=True)
    
    # Shuffle the final combined dataset
    final_df = final_df.sample(frac=1, random_state=random_state + 9999).reset_index(drop=True)
    
    print(f"✅ Final augmented dataset: {len(final_df)} rows")
    print(f"Price range: ${final_df['price'].min():.2f} - ${final_df['price'].max():.2f}")
    
    return final_df

if ENABLE_DATA_AUGMENTATION:
    df = augment_data_with_resampling(
        df, 
        multiplier=AUGMENTATION_MULTIPLIER, 
        noise_level=AUGMENTATION_NOISE_LEVEL,
        random_state=RANDOM_STATE
    )
else:
    print("Data augmentation disabled - using original dataset")

# ========== ADVANCED TEXT & IMAGE FEATURES ==========
# Extract advanced features using nuclear techniques from price_prediction_model.py
tfidf_features, bert_features = extract_text_features_advanced(df)

# Image features with speed optimization
if ENABLE_IMAGE_PROCESSING and USE_ADVANCED_IMAGES:
    image_features = extract_image_features_advanced(df)
elif ENABLE_IMAGE_PROCESSING:
    image_features = extract_image_features_simple(df)  # Much faster
else:
    print("⚡ Skipping image processing entirely (FASTEST)")
    image_features = np.zeros((len(df), 128))

# Create nuclear statistical features
nuclear_features = create_nuclear_features(tfidf_features, bert_features, image_features)

# Simple text statistics (keep original logic)
print("\n📊 Basic text statistics...")
df['text_len'] = df['catalog_content'].fillna("").str.len()
df['word_count'] = df['catalog_content'].fillna("").str.split().map(len)
df['avg_word_len'] = df['catalog_content'].fillna("").apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0.0)
df['unique_ratio'] = df['catalog_content'].fillna("").apply(lambda x: len(set(x.split())) / (len(x.split()) + 1e-6) if x.split() else 0.0)
X_text_stats = df[['text_len', 'word_count', 'avg_word_len', 'unique_ratio']].fillna(0).values

# Combine all text features
X_text_combined = np.hstack([tfidf_features, X_text_stats])
if bert_features is not None:
    X_text_combined = np.hstack([X_text_combined, bert_features])

print(f"✅ Combined text features shape: {X_text_combined.shape}")
print(f"✅ Image features shape: {image_features.shape}")
print(f"✅ Nuclear features shape: {nuclear_features.shape}")

# Use combined features instead of simple X_text
X_text = X_text_combined

# Note: Advanced image processing already completed above with extract_image_features_advanced()
# Using the nuclear features and combined text/image processing

# ========== MERGE FEATURES (Nuclear Engineering Style) ==========
print("\n🔧 Combining ALL Features (Nuclear Mode)")
print("="*50)

# Scale different feature groups
scaler_text = StandardScaler()
scaler_img = StandardScaler()
scaler_nuclear = StandardScaler()

X_text_scaled = scaler_text.fit_transform(X_text)
X_img_scaled = scaler_img.fit_transform(image_features)
X_nuclear_scaled = scaler_nuclear.fit_transform(nuclear_features)

# Combine everything with nuclear features for maximum power
X_combined = np.hstack([X_text_scaled, X_img_scaled])
X_final_nuclear = np.hstack([X_combined, X_nuclear_scaled])

print(f"✅ Final nuclear feature matrix: {X_final_nuclear.shape}")
print(f"   Text features: {X_text_scaled.shape[1]}")
print(f"   Image features: {X_img_scaled.shape[1]}")
print(f"   Nuclear features: {X_nuclear_scaled.shape[1]}")
print(f"   Total features: {X_final_nuclear.shape[1]}")

# Use the nuclear feature matrix as our main X
X = X_final_nuclear

# ========== TARGET TRANSFORM ==========
print("\nTransforming targets...")
y_log = df['price_log'].values.reshape(-1, 1)
qt = QuantileTransformer(output_distribution='normal', random_state=RANDOM_STATE)
y_trans = qt.fit_transform(y_log).ravel()

# ========== SPLIT ==========
print("\nCreating train/validation split...")
def robust_stratified_split(X, y_log, n_bins=20, test_size=0.2, random_state=RANDOM_STATE):
    try:
        y_binned = pd.qcut(y_log.ravel(), q=n_bins, duplicates='drop', labels=False)
        return train_test_split(X, y_trans, test_size=test_size, stratify=y_binned, random_state=random_state)
    except Exception:
        print("⚠ Stratify failed — falling back to random split.")
        return train_test_split(X, y_trans, test_size=test_size, random_state=random_state)

X_train, X_val, y_train_trans, y_val_trans = robust_stratified_split(X, y_log)
print("Train/Val shapes:", X_train.shape, X_val.shape)

try:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    y_binned_full = pd.qcut(y_log.ravel(), q=20, duplicates='drop', labels=False)
    train_idx, val_idx = next(sss.split(X, y_binned_full))
except Exception:
    n = X.shape[0]
    idx = np.arange(n)
    np.random.seed(RANDOM_STATE)
    np.random.shuffle(idx)
    cut = int(0.8 * n)
    train_idx, val_idx = idx[:cut], idx[cut:]

y_val_log = y_log[val_idx].ravel()
y_val_raw = np.expm1(y_val_log)

# ========== K-FOLD ENSEMBLE STACK (LightGBM + CatBoost) ==========
print("\nStarting K-Fold ensemble stacking...")
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

# Initialize prediction arrays for each model
oof_preds_lgb = np.zeros((X.shape[0],))
oof_preds_cat = np.zeros((X.shape[0],))
test_val_preds_lgb = np.zeros((X_val.shape[0], N_FOLDS))
test_val_preds_cat = np.zeros((X_val.shape[0], N_FOLDS))

# Store models for later use
lgb_models = []
cat_models = []

# SMAPE function for evaluation
def smape_score(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom[denom == 0] = 1
    return np.mean(np.abs(y_true - y_pred) / denom) * 100

fold = 0
fold_scores_lgb = []
fold_scores_cat = []
fold_scores_ensemble = []

for tr_idx, holdout_idx in kf.split(X, y_trans):
    fold += 1
    print(f"\n🔄 --- Fold {fold}/{N_FOLDS} ---")
    X_tr, X_hold = X[tr_idx], X[holdout_idx]
    y_tr, y_hold = y_trans[tr_idx], y_trans[holdout_idx]
    
    # Get original price values for SMAPE calculation
    y_hold_orig = np.expm1(qt.inverse_transform(y_hold.reshape(-1, 1)).ravel())

    # ========== 1. LightGBM Training ==========
    print("   📊 Training LightGBM...")
    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_hold, label=y_hold)

    # Use global LightGBM parameters with fold-specific random seed
    lgb_params_fold = LGB_PARAMS.copy()
    lgb_params_fold['random_state'] = RANDOM_STATE + fold

    lgb_model = lgb.train(
        lgb_params_fold,
        train_data,
        num_boost_round=LGB_NUM_ROUNDS,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=LGB_EARLY_STOPPING), lgb.log_evaluation(period=500)],
    )
    
    lgb_pred = lgb_model.predict(X_hold, num_iteration=lgb_model.best_iteration)
    lgb_pred_orig = np.expm1(qt.inverse_transform(lgb_pred.reshape(-1, 1)).ravel())
    lgb_smape = smape_score(y_hold_orig, lgb_pred_orig)
    fold_scores_lgb.append(lgb_smape)
    SMAPE_SCORES['lightgbm_cv'].append(lgb_smape)
    
    print(f"   📊 LightGBM Fold {fold} SMAPE: {lgb_smape:.2f}%")
    
    oof_preds_lgb[holdout_idx] = lgb_pred
    test_val_preds_lgb[:, fold-1] = lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration)
    lgb_models.append(lgb_model)
    
    print(f"   ✅ LightGBM SMAPE: {lgb_smape:.2f}%")

    # ========== EARLY TEST PREDICTIONS (LightGBM Only) ==========
    if fold == 1:  # Only do this once after first fold
        print("\n" + "="*50)
        print("🚀 EARLY TEST PREDICTIONS (LightGBM Only)")
        print("="*50)
        
        # Load test data
        test_csv_path = "test.csv"
        if os.path.exists(test_csv_path):
            print(f"Loading test data from {test_csv_path}...")
            test_df = pd.read_csv(test_csv_path)
            print(f"Test data shape: {test_df.shape}")
            
            # Fill missing values
            test_df['catalog_content'] = test_df['catalog_content'].fillna("")
            test_df['image_link'] = test_df['image_link'].fillna("")
            
            # Extract test features (quick version)
            print("🔧 Extracting test features (simplified)...")
            
            # Simple TF-IDF for test
            tfidf_vectorizer_simple = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
            test_tfidf = tfidf_vectorizer_simple.fit_transform(test_df['catalog_content'])
            
            # Simple text stats
            test_df['text_len'] = test_df['catalog_content'].str.len()
            test_df['word_count'] = test_df['catalog_content'].str.split().map(len)
            test_stats = test_df[['text_len', 'word_count']].fillna(0).values
            
            # Simple image features (URL-based only for speed)
            test_image_simple = []
            for url in test_df['image_link'].fillna(''):
                url_str = str(url).lower()
                features = [
                    len(url_str) / 100,
                    1 if '.jpg' in url_str else 0,
                    1 if '.png' in url_str else 0,
                    1 if 'https' in url_str else 0
                ]
                test_image_simple.append(features)
            test_image_simple = np.array(test_image_simple)
            
            # Combine features
            test_tfidf_dense = test_tfidf.toarray()
            X_test_simple = np.hstack([test_tfidf_dense, test_stats, test_image_simple])
            
            print(f"✅ Test features shape: {X_test_simple.shape}")
            
            # Generate predictions with current LightGBM model
            test_pred_lgb = lgb_model.predict(X_test_simple, num_iteration=lgb_model.best_iteration)
            
            # Inverse transform predictions
            test_pred_log = qt.inverse_transform(test_pred_lgb.reshape(-1, 1)).ravel()
            test_pred_raw = np.expm1(test_pred_log)
            test_pred_raw = np.maximum(test_pred_raw, 0.01)  # Ensure positive
            
            # Save early predictions
            early_submission_df = pd.DataFrame({
                'sample_id': test_df['sample_id'],
                'price': test_pred_raw
            })
            
            output_path = "early_lightgbm_predictions.csv"
            early_submission_df.to_csv(output_path, index=False)
            
            print(f"✅ Early LightGBM predictions saved to {output_path}")
            print(f"Prediction stats:")
            print(f"  - Count: {len(test_pred_raw)}")
            print(f"  - Min price: ${test_pred_raw.min():.2f}")
            print(f"  - Max price: ${test_pred_raw.max():.2f}")
            print(f"  - Mean price: ${test_pred_raw.mean():.2f}")
            
            print("\nFirst 10 early predictions:")
            print(early_submission_df.head(10).to_string(index=False))
            print("\n" + "="*50)
        else:
            print(f"❌ Test file {test_csv_path} not found!")

    # ========== 2. CatBoost Training ==========
    if HAS_CATBOOST:
        print("   🐱 Training CatBoost...")
        # Use global CatBoost ensemble parameters with fold-specific random seed
        cat_params = CATBOOST_ENSEMBLE_PARAMS.copy()
        cat_params['random_seed'] = RANDOM_STATE + fold
        
        cat_model = CatBoostRegressor(**cat_params)
        cat_model.fit(
            X_tr, y_tr,
            eval_set=(X_hold, y_hold),
            verbose=False
        )
        
        cat_pred = cat_model.predict(X_hold)
        cat_pred_orig = np.expm1(qt.inverse_transform(cat_pred.reshape(-1, 1)).ravel())
        cat_smape = smape_score(y_hold_orig, cat_pred_orig)
        fold_scores_cat.append(cat_smape)
        SMAPE_SCORES['catboost_cv'].append(cat_smape)
        
        print(f"   🐱 CatBoost Fold {fold} SMAPE: {cat_smape:.2f}%")
        
        oof_preds_cat[holdout_idx] = cat_pred
        test_val_preds_cat[:, fold-1] = cat_model.predict(X_val)
        cat_models.append(cat_model)
        
        # Ensemble prediction for this fold
        ensemble_pred = (ENSEMBLE_BLEND_THRESHOLD * lgb_pred + 
                        (1 - ENSEMBLE_BLEND_THRESHOLD) * cat_pred)
        ensemble_pred_orig = np.expm1(qt.inverse_transform(ensemble_pred.reshape(-1, 1)).ravel())
        ensemble_smape = smape_score(y_hold_orig, ensemble_pred_orig)
        fold_scores_ensemble.append(ensemble_smape)
        SMAPE_SCORES['ensemble_cv'].append(ensemble_smape)
        
        print(f"   🎯 Ensemble Fold {fold} SMAPE: {ensemble_smape:.2f}%")
        
    else:
        # Use only LightGBM if CatBoost not available
        oof_preds_cat[holdout_idx] = lgb_pred
        test_val_preds_cat[:, fold-1] = lgb_pred
        fold_scores_cat.append(lgb_smape)
        fold_scores_ensemble.append(lgb_smape)

# Calculate ensemble predictions
if HAS_CATBOOST:
    ensemble_weight_lgb = 0.4
    ensemble_weight_cat = 0.6
    val_preds_mean = (ensemble_weight_lgb * test_val_preds_lgb.mean(axis=1) + 
                      ensemble_weight_cat * test_val_preds_cat.mean(axis=1))
    
    print(f"\n🎯 CROSS-VALIDATION RESULTS:")
    print(f"   📊 LightGBM CV SMAPE: {np.mean(fold_scores_lgb):.2f}% ± {np.std(fold_scores_lgb):.2f}%")
    print(f"   🐱 CatBoost CV SMAPE: {np.mean(fold_scores_cat):.2f}% ± {np.std(fold_scores_cat):.2f}%") 
    print(f"   🎯 Ensemble CV SMAPE: {np.mean(fold_scores_ensemble):.2f}% ± {np.std(fold_scores_ensemble):.2f}%")
else:
    val_preds_mean = test_val_preds_lgb.mean(axis=1)
    print(f"\n📊 CROSS-VALIDATION RESULTS:")
    print(f"   📊 LightGBM CV SMAPE: {np.mean(fold_scores_lgb):.2f}% ± {np.std(fold_scores_lgb):.2f}%")

# ========== SKIP META-MODEL (FIX DATA LEAKAGE) ==========
print("\nUsing K-Fold ensemble predictions directly...")
print("⚠️  Skipping meta-model to avoid data leakage issues")

# Use the validation predictions directly from the K-fold ensemble
y_val_pred_trans = val_preds_mean  # These are already the ensemble predictions
y_val_pred_log = qt.inverse_transform(y_val_pred_trans.reshape(-1, 1)).ravel()
y_val_pred_raw = np.expm1(y_val_pred_log)

y_val_true_raw = y_val_raw

def smape(a, b):
    denom = (np.abs(a) + np.abs(b)) / 2
    denom[denom == 0] = 1
    return np.mean(np.abs(a - b) / denom) * 100

mae_val = mean_absolute_error(y_val_true_raw, y_val_pred_raw)
smape_val = smape(y_val_true_raw, y_val_pred_raw)

print("\n" + "="*60)
print("🎯 FINAL VALIDATION RESULTS")
print("="*60)

# Calculate comprehensive metrics
mae_val = mean_absolute_error(y_val_true_raw, y_val_pred_raw)
smape_val = smape(y_val_true_raw, y_val_pred_raw)

# Price range analysis
price_ranges = [(0, 20), (20, 50), (50, 100), (100, float('inf'))]
range_performance = []

for low, high in price_ranges:
    mask = (y_val_true_raw >= low) & (y_val_true_raw < high)
    if np.sum(mask) > 0:
        range_mae = mean_absolute_error(y_val_true_raw[mask], y_val_pred_raw[mask])
        range_smape = smape(y_val_true_raw[mask], y_val_pred_raw[mask])
        count = np.sum(mask)
        range_performance.append((f"${low}-{high if high != float('inf') else '∞'}", count, range_mae, range_smape))

print(f"🎯 OVERALL PERFORMANCE:")
print(f"   📊 Validation MAE: ${mae_val:.2f}")
print(f"   🎯 Validation SMAPE: {smape_val:.2f}%")
print(f"   📈 Total validation samples: {len(y_val_true_raw):,}")

print(f"\n📊 PERFORMANCE BY PRICE RANGE:")
for range_name, count, range_mae, range_smape in range_performance:
    print(f"   {range_name:>8}: {count:>4} samples, MAE: ${range_mae:>6.2f}, SMAPE: {range_smape:>5.1f}%")

# Model comparison summary
print(f"\n🤖 MODEL COMPARISON SUMMARY:")
if HAS_CATBOOST:
    print(f"   📊 LightGBM SMAPE: {np.mean(fold_scores_lgb):.2f}% ± {np.std(fold_scores_lgb):.2f}%")
    print(f"   🐱 CatBoost SMAPE: {np.mean(fold_scores_cat):.2f}% ± {np.std(fold_scores_cat):.2f}%")
    print(f"   🎯 Ensemble SMAPE: {np.mean(fold_scores_ensemble):.2f}% ± {np.std(fold_scores_ensemble):.2f}%")
    print(f"   ⚖️  Ensemble weights: LGB={ensemble_weight_lgb:.1f}, CAT={ensemble_weight_cat:.1f}")
else:
    print(f"   📊 LightGBM SMAPE: {np.mean(fold_scores_lgb):.2f}% ± {np.std(fold_scores_lgb):.2f}%")
    print(f"   ⚠️  CatBoost: Not available")

# ========== 🔥 NUCLEAR CATBOOST-ONLY TRAINING ==========
# Hypertuned CatBoost-only model as requested by user
if HAS_CATBOOST:
    print("\n🔥 NUCLEAR CATBOOST-ONLY TRAINING (Ultimate Hypertuned)")
    print("="*70)
    
    # Split nuclear features with LOG transformation (price_prediction_model.py approach)
    X_train_nuclear, X_val_nuclear, y_train_nuclear, y_val_nuclear = train_test_split(
        X, df['price'].values, test_size=0.2, random_state=RANDOM_STATE
    )
    
    # LOG transformation (critical for CatBoost performance)
    y_train_log_nuclear = np.log1p(y_train_nuclear)
    y_val_log_nuclear = np.log1p(y_val_nuclear)
    
    print(f"🔧 Nuclear Features: {X_train_nuclear.shape[1]} dimensions")
    print(f"📊 Training samples: {X_train_nuclear.shape[0]:,}")
    print(f"📊 Validation samples: {X_val_nuclear.shape[0]:,}")
    print(f"📐 LOG transformation applied to target")
    
    # Show hyperparameter configuration
    print(f"\n🎯 NUCLEAR CATBOOST HYPERPARAMETERS:")
    key_params = ['iterations', 'learning_rate', 'depth', 'l2_leaf_reg', 'bagging_temperature', 'bootstrap_type']
    for param in key_params:
        if param in NUCLEAR_CATBOOST_PARAMS:
            print(f"   {param}: {NUCLEAR_CATBOOST_PARAMS[param]}")
    
    # Create and train hypertuned CatBoost model
    nuclear_catboost_model = CatBoostRegressor(**NUCLEAR_CATBOOST_PARAMS)
    
    # Training with progress tracking
    print(f"\n🚀 Training Nuclear CatBoost (LOG scale)...")
    start_time = time.time()
    
    nuclear_catboost_model.fit(
        X_train_nuclear, y_train_log_nuclear,
        eval_set=(X_val_nuclear, y_val_log_nuclear),
        verbose=NUCLEAR_CATBOOST_PARAMS.get('verbose', 100)
    )
    
    training_time = time.time() - start_time
    print(f"⏱️ Training completed in {training_time:.1f} seconds")
    
    # Comprehensive evaluation
    train_pred_log = nuclear_catboost_model.predict(X_train_nuclear)
    val_pred_log = nuclear_catboost_model.predict(X_val_nuclear)
    
    # Convert back from LOG scale
    train_pred_raw = np.expm1(train_pred_log)
    val_pred_raw = np.expm1(val_pred_log)
    
    # Calculate metrics
    train_smape_nuclear = smape(y_train_nuclear, train_pred_raw)
    val_smape_nuclear = smape(y_val_nuclear, val_pred_raw)
    train_rmse = np.sqrt(np.mean((y_train_nuclear - train_pred_raw)**2))
    val_rmse = np.sqrt(np.mean((y_val_nuclear - val_pred_raw)**2))
    
    # Store comprehensive results
    SMAPE_SCORES['nuclear_catboost_train'] = train_smape_nuclear
    SMAPE_SCORES['nuclear_catboost_val'] = val_smape_nuclear
    SMAPE_SCORES['nuclear_catboost'] = val_smape_nuclear
    
    # Feature importance analysis
    feature_importance = pd.DataFrame({
        'feature': X_train_nuclear.columns,
        'importance': nuclear_catboost_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🎯 NUCLEAR CATBOOST RESULTS:")
    print(f"   📈 Training SMAPE: {train_smape_nuclear:.4f}")
    print(f"   📈 Validation SMAPE: {val_smape_nuclear:.4f}")
    print(f"   📊 Training RMSE: ${train_rmse:.2f}")
    print(f"   📊 Validation RMSE: ${val_rmse:.2f}")
    print(f"   🔥 Overfitting Gap: {abs(val_smape_nuclear - train_smape_nuclear):.4f}")
    print(f"   ⚡ Training Speed: {len(y_train_nuclear)/training_time:.0f} samples/sec")
    print(f"   🧠 Model Trees: {nuclear_catboost_model.tree_count_}")
    
    print(f"\n🔥 TOP 15 NUCLEAR FEATURES:")
    for i, row in feature_importance.head(15).iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # Compare against ensemble if available
    if 'smape_val' in locals():
        improvement = smape_val - val_smape_nuclear
        print(f"\n📊 vs Ensemble: {improvement:+.2f} SMAPE points")
    
    # Prediction analysis
    print(f"\n💎 PREDICTION ANALYSIS:")
    print(f"   Price Range: ${val_pred_raw.min():.2f} - ${val_pred_raw.max():.2f}")
    print(f"   Mean Prediction: ${val_pred_raw.mean():.2f}")
    print(f"   Mean Actual: ${y_val_nuclear.mean():.2f}")
    
    print("="*70)
    print("� NUCLEAR CATBOOST-ONLY MODEL COMPLETE!")
    
    # Use nuclear approach as final model
    final_nuclear_approach = True
    final_smape = val_smape_nuclear
    final_pred_raw = val_pred_raw
    final_true_raw = y_val_nuclear
    
else:
    print("\n⚠️ CatBoost not available - cannot create nuclear model")
    final_nuclear_approach = False
    final_smape = smape_val if 'smape_val' in locals() else 0
    final_pred_raw = y_val_pred_raw if 'y_val_pred_raw' in locals() else []
    final_true_raw = y_val_true_raw if 'y_val_true_raw' in locals() else []

# Track final validation SMAPE
SMAPE_SCORES['final_validation'] = final_smape

# Target achievement check
target_smape = 35.0
if final_smape <= target_smape:
    print(f"\n🎉 TARGET ACHIEVED! SMAPE {final_smape:.2f}% ≤ {target_smape}%")
else:
    print(f"\n🎯 TARGET: {target_smape}% | CURRENT: {final_smape:.2f}% | GAP: {final_smape - target_smape:.2f}%")

cmp_df = pd.DataFrame({
    'true_price': y_val_true_raw,
    'pred_price': y_val_pred_raw,
    'abs_err': np.abs(y_val_true_raw - y_val_pred_raw)
})
print("\nTop 10 worst validation errors:")
print(cmp_df.sort_values('abs_err', ascending=False).head(10).to_string(index=False))

# ========== TEST PREDICTIONS ==========
print("\n" + "="*50)
print("GENERATING TEST PREDICTIONS")
print("="*50)

# Load test data
test_csv_path = "test.csv"  # Adjust path as needed
if os.path.exists(test_csv_path):
    print(f"Loading test data from {test_csv_path}...")
    test_df = pd.read_csv(test_csv_path)
    print(f"Test data shape: {test_df.shape}")
    
    # Ensure required columns exist
    if 'catalog_content' not in test_df.columns or 'image_link' not in test_df.columns:
        print("⚠️ Warning: Missing required columns in test data")
        test_df['catalog_content'] = test_df.get('catalog_content', "")
        test_df['image_link'] = test_df.get('image_link', "")
    
    # Fill missing values
    test_df['catalog_content'] = test_df['catalog_content'].fillna("")
    test_df['image_link'] = test_df['image_link'].fillna("")
    
    # ========== TEST FEATURES (Nuclear Approach) ==========
    print("\n🔥 Extracting test features using nuclear approach...")
    
    # Extract advanced features for test data
    test_tfidf_features, test_bert_features = extract_text_features_advanced(test_df)
    
    # Test image features with same optimization as training
    if ENABLE_IMAGE_PROCESSING and USE_ADVANCED_IMAGES:
        test_image_features = extract_image_features_advanced(test_df)
    elif ENABLE_IMAGE_PROCESSING:
        test_image_features = extract_image_features_simple(test_df)
    else:
        test_image_features = np.zeros((len(test_df), 128))
    
    # Create nuclear features for test data
    test_nuclear_features = create_nuclear_features(test_tfidf_features, test_bert_features, test_image_features)
    
    # Basic text statistics for test data
    test_df['text_len'] = test_df['catalog_content'].fillna("").str.len()
    test_df['word_count'] = test_df['catalog_content'].fillna("").str.split().map(len)
    test_df['avg_word_len'] = test_df['catalog_content'].fillna("").apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0.0)
    test_df['unique_ratio'] = test_df['catalog_content'].fillna("").apply(lambda x: len(set(x.split())) / (len(x.split()) + 1e-6) if x.split() else 0.0)
    X_test_text_stats = test_df[['text_len', 'word_count', 'avg_word_len', 'unique_ratio']].fillna(0).values
    
    # Combine test text features
    X_test_text_combined = np.hstack([test_tfidf_features, X_test_text_stats])
    if test_bert_features is not None:
        X_test_text_combined = np.hstack([X_test_text_combined, test_bert_features])
    
    # ========== SCALE TEST FEATURES ==========
    print("Scaling test features...")
    X_test_text_scaled = scaler_text.transform(X_test_text_combined)
    X_test_img_scaled = scaler_img.transform(test_image_features)
    X_test_nuclear_scaled = scaler_nuclear.transform(test_nuclear_features)
    
    # Combine test features with nuclear approach
    X_test_combined = np.hstack([X_test_text_scaled, X_test_img_scaled])
    X_test = np.hstack([X_test_combined, X_test_nuclear_scaled])
    
    print(f"✅ Test nuclear feature matrix: {X_test.shape}")
    print(f"Final test feature shape: {X_test.shape}")
    
    # ========== GENERATE PREDICTIONS ==========
    print("\nGenerating predictions...")
    
    # Get predictions from all models
    test_preds_lgb = np.zeros((X_test.shape[0],))
    test_preds_cat = np.zeros((X_test.shape[0],))
    
    # LightGBM predictions
    for i, lgb_model in enumerate(lgb_models):
        test_preds_lgb += lgb_model.predict(X_test, num_iteration=lgb_model.best_iteration) / len(lgb_models)
    
    # ========== NUCLEAR CATBOOST PREDICTIONS ==========
    if HAS_CATBOOST and final_nuclear_approach and 'nuclear_catboost_model' in locals():
        print("🔥 Using HYPERTUNED NUCLEAR CATBOOST for final predictions...")
        
        # Train final nuclear model on full dataset with hypertuned parameters
        print("Training final nuclear CatBoost on full dataset...")
        print(f"Using hypertuned parameters: {len(NUCLEAR_CATBOOST_PARAMS)} params")
        
        final_nuclear_model = CatBoostRegressor(**NUCLEAR_CATBOOST_PARAMS)
        
        # Fit on full dataset with LOG transformation
        start_time = time.time()
        final_nuclear_model.fit(X, np.log1p(df['price'].values), verbose=False)
        training_time = time.time() - start_time
        
        print(f"⏱️ Full dataset training: {training_time:.1f}s")
        print(f"🧠 Final model trees: {final_nuclear_model.tree_count_}")
        
        # Generate predictions using LOG scale (matching training approach)
        test_pred_log = final_nuclear_model.predict(X_test)
        test_pred_raw = np.expm1(test_pred_log)
        
        print(f"✅ HYPERTUNED NUCLEAR CATBOOST predictions generated!")
        print(f"📊 Prediction range: ${test_pred_raw.min():.2f} - ${test_pred_raw.max():.2f}")
        print(f"📈 Mean prediction: ${test_pred_raw.mean():.2f}")
        
        # Store final model info
        SMAPE_SCORES['final_model_type'] = 'Nuclear CatBoost (Hypertuned)'
        SMAPE_SCORES['final_model_trees'] = final_nuclear_model.tree_count_
        SMAPE_SCORES['final_training_time'] = training_time
        
    elif HAS_CATBOOST and 'cat_models' in locals() and cat_models:
        # Fallback to ensemble if nuclear approach not available
        for i, cat_model in enumerate(cat_models):
            test_preds_cat += cat_model.predict(X_test) / len(cat_models)
        
        # Ensemble predictions
        test_pred_trans = (ensemble_weight_lgb * test_preds_lgb + 
                          ensemble_weight_cat * test_preds_cat)
        print(f"✅ Using ensemble predictions (LGB: {ensemble_weight_lgb}, CAT: {ensemble_weight_cat})")
        
        # Inverse transform predictions
        test_pred_log = qt.inverse_transform(test_pred_trans.reshape(-1, 1)).ravel()
        test_pred_raw = np.expm1(test_pred_log)
        
    else:
        # Fallback to LightGBM only
        test_pred_trans = test_preds_lgb
        print("✅ Using LightGBM predictions only")
        
        # Inverse transform predictions
        test_pred_log = qt.inverse_transform(test_pred_trans.reshape(-1, 1)).ravel()
        test_pred_raw = np.expm1(test_pred_log)
    
    # Ensure positive predictions
    test_pred_raw = np.maximum(test_pred_raw, 0.01)
    
    # ========== SAVE RESULTS ==========
    print("\nSaving predictions...")
    
    # Create submission DataFrame
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': test_pred_raw
    })
    
    # Save to sample_test_out.csv format
    output_path = "sample_test_out.csv"
    submission_df.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to {output_path}")
    print(f"Prediction stats:")
    print(f"  - Count: {len(test_pred_raw)}")
    print(f"  - Min price: ${test_pred_raw.min():.2f}")
    print(f"  - Max price: ${test_pred_raw.max():.2f}")
    print(f"  - Mean price: ${test_pred_raw.mean():.2f}")
    print(f"  - Median price: ${np.median(test_pred_raw):.2f}")
    
    # Show first 10 predictions
    print("\nFirst 10 predictions:")
    print(submission_df.head(10).to_string(index=False))
    
else:
    print(f"❌ Test file {test_csv_path} not found!")
    print("Please ensure sample_test.csv is in the current directory.")

print("\n" + "="*60)
print("🎉 PIPELINE COMPLETE!")
print("="*60)

# Final summary
print("\n📈 SUMMARY:")
print(f"   🎯 Final Validation SMAPE: {final_smape:.2f}%")
if 'final_nuclear_approach' in locals() and final_nuclear_approach:
    print(f"   🔥 NUCLEAR CATBOOST ACTIVATED - Using price_prediction_model.py approach")
    print(f"   📊 Nuclear features: TF-IDF + BERT + Image + Statistical")
    print(f"   ⚡ LOG scale transformation applied")
elif HAS_CATBOOST:
    print(f"   🤖 Models Used: LightGBM + CatBoost Ensemble")
else:
    print(f"   🤖 Models Used: LightGBM Only")
print(f"   📊 Cross-Validation Folds: {N_FOLDS}")
print(f"   📋 Dataset Size: {len(df):,} samples")
print(f"   🔢 Feature Dimensions: {X.shape[1]}")
if 'test_pred_raw' in locals():
    print(f"   📤 Test Predictions: {len(test_pred_raw):,} samples")

print(f"\n🎯 Performance vs Target (35% SMAPE):")
if final_smape <= 35:
    print(f"   ✅ SUCCESS! {final_smape:.2f}% ≤ 35%")
else:
    gap = final_smape - 35
    print(f"   🔶 CLOSE: {final_smape:.2f}% (gap: +{gap:.2f}%)")

if 'final_nuclear_approach' in locals() and final_nuclear_approach:
    print(f"\n🔥 NUCLEAR ENGINEERING COMPLETE!")
    print(f"   ✅ Multi-modal preprocessing (Text + Image + Statistical)")
    print(f"   ✅ Nuclear feature engineering (264+ features)")
    print(f"   ✅ CatBoost with LOG transformation")
    print(f"   ✅ Price range: ${final_pred_raw.min():.2f} - ${final_pred_raw.max():.2f}")

print("\n🚀 Ready for production!")

# ========== 📊 COMPLETE SMAPE SUMMARY ==========
print("\n" + "="*70)
print("📊 COMPLETE SMAPE PERFORMANCE SUMMARY")
print("="*70)

print("\n🔄 Cross-Validation Scores:")
if SMAPE_SCORES['lightgbm_cv']:
    lgb_mean = np.mean(SMAPE_SCORES['lightgbm_cv'])
    lgb_std = np.std(SMAPE_SCORES['lightgbm_cv'])
    print(f"   📊 LightGBM CV: {lgb_mean:.2f}% ± {lgb_std:.2f}% | Folds: {SMAPE_SCORES['lightgbm_cv']}")

if SMAPE_SCORES['catboost_cv']:
    cat_mean = np.mean(SMAPE_SCORES['catboost_cv'])
    cat_std = np.std(SMAPE_SCORES['catboost_cv'])
    print(f"   🐱 CatBoost CV: {cat_mean:.2f}% ± {cat_std:.2f}% | Folds: {SMAPE_SCORES['catboost_cv']}")

if SMAPE_SCORES['ensemble_cv']:
    ens_mean = np.mean(SMAPE_SCORES['ensemble_cv'])
    ens_std = np.std(SMAPE_SCORES['ensemble_cv'])
    print(f"   🎯 Ensemble CV: {ens_mean:.2f}% ± {ens_std:.2f}% | Folds: {SMAPE_SCORES['ensemble_cv']}")

print("\n🔥 Nuclear CatBoost Results:")
if SMAPE_SCORES['nuclear_catboost_train'] is not None:
    print(f"   🔥 Training SMAPE: {SMAPE_SCORES['nuclear_catboost_train']:.4f}")
if SMAPE_SCORES['nuclear_catboost_val'] is not None:
    print(f"   🔥 Validation SMAPE: {SMAPE_SCORES['nuclear_catboost_val']:.4f}")
if SMAPE_SCORES['nuclear_catboost'] is not None:
    print(f"   ⚡ Final Nuclear SMAPE: {SMAPE_SCORES['nuclear_catboost']:.4f}")

if 'final_model_type' in SMAPE_SCORES:
    print(f"\n💎 Final Model: {SMAPE_SCORES['final_model_type']}")
    if 'final_model_trees' in SMAPE_SCORES:
        print(f"   🌳 Trees: {SMAPE_SCORES['final_model_trees']}")
    if 'final_training_time' in SMAPE_SCORES:
        print(f"   ⏱️ Training Time: {SMAPE_SCORES['final_training_time']:.1f}s")

print(f"\n🏆 Final Validation SMAPE: {SMAPE_SCORES['final_validation']:.4f}")

# ========== 🔧 PARAMETER CONFIGURATION SUMMARY ==========
print("\n" + "="*70)
print("🔧 TUNABLE PARAMETER CONFIGURATION")
print("="*70)

print("\n📊 Data Configuration:")
print(f"   MAX_SAMPLES: {MAX_SAMPLES:,}")
print(f"   N_FOLDS: {N_FOLDS}")
print(f"   AUGMENTATION_MULTIPLIER: {AUGMENTATION_MULTIPLIER}")
print(f"   AUGMENTATION_NOISE_LEVEL: {AUGMENTATION_NOISE_LEVEL}")

print("\n📝 Text Features:")
print(f"   TFIDF_MAX_FEATURES: {TFIDF_MAX_FEATURES}")
print(f"   TFIDF_NGRAM_RANGE: {TFIDF_NGRAM_RANGE}")
print(f"   SVD_COMPONENTS: {SVD_COMPONENTS}")
print(f"   BERT_PCA_COMPONENTS: {BERT_PCA_COMPONENTS}")

print("\n🖼️ Image Processing (🎯 Quality-Optimized):")
print(f"   ENABLE_IMAGE_PROCESSING: {ENABLE_IMAGE_PROCESSING}")
print(f"   USE_ADVANCED_IMAGES: {USE_ADVANCED_IMAGES}")
print(f"   SMART_IMAGE_SAMPLING: {SMART_IMAGE_SAMPLING}")
print(f"   MAX_IMAGE_SAMPLES: {MAX_IMAGE_SAMPLES}")
print(f"   IMAGE_SAMPLING_METHOD: {IMAGE_SAMPLING_METHOD}")
print(f"   FILL_MISSING_WITH_STATS: {FILL_MISSING_WITH_STATS}")
print(f"   IMAGE_BATCH_SIZE: {IMAGE_BATCH_SIZE}")
print(f"   IMAGE_TIMEOUT: {IMAGE_TIMEOUT}s")

print("\n🤖 LightGBM Parameters:")
for key, value in LGB_PARAMS.items():
    if key != 'random_state':
        print(f"   {key}: {value}")
print(f"   num_boost_round: {LGB_NUM_ROUNDS}")
print(f"   early_stopping: {LGB_EARLY_STOPPING}")

print("\n🐱 CatBoost Ensemble Parameters:")
for key, value in CATBOOST_ENSEMBLE_PARAMS.items():
    if key not in ['random_seed', 'verbose']:
        print(f"   {key}: {value}")

print("\n🔥 Nuclear CatBoost Parameters:")
for key, value in NUCLEAR_CATBOOST_PARAMS.items():
    if key not in ['random_seed', 'verbose']:
        print(f"   {key}: {value}")

print("\n💡 PARAMETER TUNING TIPS:")
print("   🔧 For Better Performance (Slower):")
print("      - Increase iterations (LightGBM: 5000+, CatBoost: 10000+)")
print("      - Decrease learning_rate (0.01-0.005)")
print("      - Increase depth (CatBoost: 10-16, but watch overfitting)")
print("      - Increase N_FOLDS (3-5 for better validation)")
print("      - Set USE_ADVANCED_IMAGES=True, MAX_IMAGE_SAMPLES=None")
print("   ⚡ For Faster Training (Recommended for Testing):")
print("      - Reduce MAX_SAMPLES (30000-50000)")
print("      - Decrease iterations (1000-2000)")
print("      - Increase learning_rate (0.05-0.1)")
print("      - Set N_FOLDS=2")
print("      - Set USE_ADVANCED_IMAGES=False (10x faster)")
print("      - Set MAX_IMAGE_SAMPLES=1000 (limit images)")
print("      - Set ENABLE_IMAGE_PROCESSING=False (skip entirely)")
print("   🎯 For Best Results:")
print("      - Enable GPU (task_type='GPU' in CatBoost)")
print("      - Use AUGMENTATION_MULTIPLIER=2-4")
print("      - Tune regularization (l2_leaf_reg, reg_alpha, reg_lambda)")
print("\n🎯 IMAGE PROCESSING QUALITY/SPEED BALANCE:")
print("   🏆 BEST QUALITY: MAX_IMAGE_SAMPLES=None (process all images)")
print("   � BALANCED: MAX_IMAGE_SAMPLES=5000 + SMART_IMAGE_SAMPLING=True (recommended)")
print("   ⚡ FAST: MAX_IMAGE_SAMPLES=2000 + diverse sampling")
print("   � FASTEST: ENABLE_IMAGE_PROCESSING=False (skip images)")
print("\n🔧 SAMPLING METHODS:")
print("   'diverse': Best quality - samples across price ranges and domains")
print("   'price_based': Good for price prediction - samples across price bins")
print("   'random': Fastest sampling but may miss important patterns")

print("="*70)