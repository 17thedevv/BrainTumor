"""Local research demo. Open http://127.0.0.1:8080 after starting."""
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import joblib
import torch
from PIL import Image, UnidentifiedImageError
from demo_model import predict


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type='application/json; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/':
            self.respond(200,Path(__file__).with_name('index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path == '/api/status':
            self.respond(200,json.dumps(self.server.payload['metadata']).encode())
        else:
            self.respond(404,b'{}')

    def do_POST(self):
        if self.path != '/api/predict':
            return self.respond(404,b'{}')
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 12_000_000:
                raise ValueError('Chọn ảnh dưới 8 MB.')
            request = json.loads(self.rfile.read(length))
            raw = base64.b64decode(request['image'],validate=True)
            if len(raw) > 8_000_000:
                raise ValueError('Chọn ảnh dưới 8 MB.')
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in ('PNG','JPEG'):
                    raise ValueError('Chọn ảnh PNG hoặc JPG.')
                image.load()
                result = predict(self.server.payload,image)
            self.respond(200,json.dumps(result).encode())
        except (ValueError,KeyError,TypeError,UnidentifiedImageError,OSError,Image.DecompressionBombError) as error:
            self.respond(400,json.dumps({'error':str(error)},ensure_ascii=False).encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=Path(__file__).parent/'artifacts/demo.joblib')
    parser.add_argument('--port',type=int,default=8080)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error('Thiếu model. Chạy demo_model.py theo README trước.')
    torch.set_num_threads(2)
    # joblib contains executable Python objects. Load only checkpoints built by this repository.
    payload = joblib.load(args.model)
    server = HTTPServer(('127.0.0.1',args.port),Handler)
    server.payload = payload
    print(f'MRI demo: http://127.0.0.1:{args.port}',flush=True)
    server.serve_forever()
