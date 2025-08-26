import time
from flask import Flask, request, jsonify

app = Flask(__name__)

# Địa chỉ IP và port của server
HOST = '10.116.3.1'
PORT = 50000

@app.route('/', methods=['GET', 'POST'])
def handle_root():
    if request.method == 'GET':
        print(f"Nhận được yêu cầu GET từ client.")
        print("Đang chờ 1 giây trước khi phản hồi...")
        time.sleep(1)
        response_data = {"status": "ok1"}
        print(f"Gửi phản hồi GET: {response_data}")
        return jsonify(response_data)
    elif request.method == 'POST':
        print("Nhận được yêu cầu POST đến '/'")
        return "OK", 200

@app.route('/v2/missions-management/skip-action', methods=['POST'])
def handle_skip_action():
    print("Nhận được yêu cầu POST đến '/v2/missions-management/skip-action'")
    return "OK", 200

@app.route('/v2/missions-management/resume', methods=['POST'])
def handle_resume():
    print("Nhận được yêu cầu POST đến '/v2/missions-management/resume'")
    return "OK", 200

if __name__ == '__main__':
    # Lưu ý: host='0.0.0.0' để server có thể truy cập từ bên ngoài.
    # Khi chạy, Flask sẽ tự động bind đến tất cả các interface.
    # Trong trường hợp này, bạn vẫn có thể truy cập từ 10.116.3.1.
    app.run(host='0.0.0.0', port=PORT)