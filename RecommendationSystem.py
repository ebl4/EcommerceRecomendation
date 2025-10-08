import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class RecommendationSystem:
    def __init__(self):
        self.product_model = None
        self.collaborative_model = None
        self.scaler = StandardScaler()
        
    def load_ecommerce_data(self):
        """Simulate real e-commerce data"""
        np.random.seed(42)
        
        # User data
        self.users = pd.DataFrame({
            'user_id': range(1, 1001),
            'age': np.random.randint(18, 70, 1000),
            'annual_income': np.random.normal(50000, 20000, 1000)
        })
        
        # Product data
        self.products = pd.DataFrame({
            'product_id': range(1, 101),
            'category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], 100),
            'price': np.random.uniform(10, 1000, 100),
            'average_rating': np.random.uniform(3, 5, 100),
            'monthly_sales': np.random.randint(10, 1000, 100)
        })
        
        # Purchase history (user-product matrix)
        self.purchases = pd.DataFrame({
            'user_id': np.random.randint(1, 1001, 5000),
            'product_id': np.random.randint(1, 101, 5000),
            'rating': np.random.randint(1, 6, 5000),
            'timestamp': pd.date_range('2023-01-01', periods=5000, freq='H')
        })
        
        print("Data loaded:")
        print(f"- Users: {len(self.users)}")
        print(f"- Products: {len(self.products)}")
        print(f"- Interactions: {len(self.purchases)}")
    
    def content_based_recommendation(self, product_id, n_recommendations=5):
        """Recommend similar products based on characteristics"""
        # Prepare product features
        features = self.products[['price', 'average_rating', 'monthly_sales']].copy()
        
        # One-hot encoding for category
        categories_dummies = pd.get_dummies(self.products['category'])
        features = pd.concat([features, categories_dummies], axis=1)
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # KNN model for similarity
        self.product_model = NearestNeighbors(n_neighbors=n_recommendations+1, metric='cosine')
        self.product_model.fit(features_scaled)
        
        # Find similar products
        product_idx = product_id - 1
        distances, indices = self.product_model.kneighbors([features_scaled[product_idx]])
        
        recommended_products = []
        for i in range(1, len(indices[0])):
            idx = indices[0][i]
            product = self.products.iloc[idx]
            similarity = 1 - distances[0][i]
            recommended_products.append({
                'product_id': product['product_id'],
                'name': f"Product {product['product_id']}",
                'category': product['category'],
                'price': product['price'],
                'similarity': similarity
            })
        
        return recommended_products
    
    def collaborative_recommendation(self, user_id, n_recommendations=5):
        """Recommend products based on similar users' behavior"""
        # Create user-product matrix
        interaction_matrix = self.purchases.pivot_table(
            index='user_id', 
            columns='product_id', 
            values='rating', 
            fill_value=0
        )
        
        # Dimensionality reduction with SVD
        svd = TruncatedSVD(n_components=20, random_state=42)
        reduced_matrix = svd.fit_transform(interaction_matrix)
        
        # User similarity model
        self.collaborative_model = NearestNeighbors(n_neighbors=10, metric='cosine')
        self.collaborative_model.fit(reduced_matrix)
        
        # Find similar users
        if user_id in interaction_matrix.index:
            user_idx = interaction_matrix.index.get_loc(user_id)
            distances, indices = self.collaborative_model.kneighbors([reduced_matrix[user_idx]])
            
            # Recommend products from similar users
            similar_users = interaction_matrix.iloc[indices[0]]
            recommended_products = similar_users.mean().sort_values(ascending=False).head(n_recommendations)
            
            recommendations = []
            for product_id, score in recommended_products.items():
                product = self.products[self.products['product_id'] == product_id].iloc[0]
                recommendations.append({
                    'product_id': product_id,
                    'name': f"Product {product_id}",
                    'category': product['category'],
                    'price': product['price'],
                    'recommendation_score': score
                })
            
            return recommendations
        else:
            return self.popular_recommendations(n_recommendations)
    
    def popular_recommendations(self, n_recommendations=5):
        """Recommend popular products for new users"""
        popular_products = self.purchases.groupby('product_id').agg({
            'rating': 'mean',
            'user_id': 'count'
        }).rename(columns={'user_id': 'purchase_count'}).sort_values('purchase_count', ascending=False)
        
        recommendations = []
        for product_id in popular_products.head(n_recommendations).index:
            product = self.products[self.products['product_id'] == product_id].iloc[0]
            recommendations.append({
                'product_id': product_id,
                'name': f"Product {product_id}",
                'category': product['category'],
                'price': product['price'],
                'popularity': popular_products.loc[product_id, 'purchase_count']
            })
        
        return recommendations

# Usage example
system = RecommendationSystem()
system.load_ecommerce_data()

print("=== CONTENT-BASED RECOMMENDATION ===")
content_recommendations = system.content_based_recommendation(5)
for rec in content_recommendations:
    print(f"Product {rec['product_id']} - {rec['category']} - ${rec['price']:.2f} - Similarity: {rec['similarity']:.3f}")

print("\n=== COLLABORATIVE RECOMMENDATION ===")
collab_recommendations = system.collaborative_recommendation(10)
for rec in collab_recommendations:
    print(f"Product {rec['product_id']} - {rec['category']} - ${rec['price']:.2f} - Score: {rec['recommendation_score']:.3f}")