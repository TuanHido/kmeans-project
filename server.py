from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import io

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload_run_kmeans', methods=['POST'])
def upload_run_kmeans():
    # 1. Kiểm tra xem người dùng có gửi file lên không
    if 'file' not in request.files:
        return jsonify({'error': 'Không tìm thấy file đính kèm'}), 400
    
    file = request.files['file']
    k = int(request.form.get('k', 3)) # Nhận biến K từ form data
    
    if file.filename == '':
        return jsonify({'error': 'Bạn chưa chọn file CSV'}), 400

    try:
        # 2. Đọc trực tiếp file từ bộ nhớ đệm (không cần lưu xuống ổ cứng)
        df_students = pd.read_csv(file)
        
        features = ['math score', 'reading score', 'writing score']
        
        # Kiểm tra file CSV có đúng cấu trúc cột không
        if not all(col in df_students.columns for col in features):
            return jsonify({'error': 'File CSV không đúng định dạng. Cần có các cột: math score, reading score, writing score'}), 400

        # 3. Tiền xử lý
        df_clean = df_students.dropna(subset=features).copy()
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(df_clean[features])
        
        # 4. Chạy K-Means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        df_clean['Cluster'] = kmeans.fit_predict(scaled_features)
        
        centroids_scaled = kmeans.cluster_centers_
        centroids = scaler.inverse_transform(centroids_scaled)
        
        # 5. Phân tích kết quả
        result_data = []
        for i in range(k):
            cluster_points = df_clean[df_clean['Cluster'] == i]
            center_math, center_reading, center_writing = centroids[i]
            avg_score = (center_math + center_reading + center_writing) / 3
            
            if avg_score >= 80:
                profile = "Nhóm Học sinh Xuất sắc"
            elif avg_score >= 60:
                profile = "Nhóm Học sinh Khá/Trung bình"
            else:
                profile = "Nhóm Cần hỗ trợ học tập"

            points_data = []
            for _, row in cluster_points.iterrows():
                points_data.append({
                    'x': row['math score'], 
                    'y': (row['reading score'] + row['writing score']) / 2
                })
                
            result_data.append({
                'cluster_id': i,
                'profile': profile,
                'centroid': {
                    'x': round(center_math, 2), 
                    'y': round((center_reading + center_writing) / 2, 2)
                },
                'avg_math': round(center_math, 2),
                'avg_reading': round(center_reading, 2),
                'avg_writing': round(center_writing, 2),
                'points': points_data
            })
            
        return jsonify({'clusters': result_data})

    except Exception as e:
        return jsonify({'error': f'Lỗi khi xử lý file: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)