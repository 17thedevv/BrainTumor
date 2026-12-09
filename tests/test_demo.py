import base64
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT/'artifacts/demo.joblib').exists(), 'Build demo checkpoint first')
class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port=sock.getsockname()[1]
        cls.base=f'http://127.0.0.1:{port}'
        cls.process=subprocess.Popen([sys.executable,str(ROOT/'app.py'),'--port',str(port)],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                with urlopen(cls.base+'/api/status',timeout=2):
                    return
            except (URLError,TimeoutError):
                if cls.process.poll() is not None:
                    raise RuntimeError('Demo exited during startup')
                time.sleep(.1)
        cls.process.terminate()
        raise RuntimeError('Demo startup timed out')

    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        cls.process.wait(timeout=10)

    def post(self,image):
        request=Request(self.base+'/api/predict',data=json.dumps({'image':image}).encode(),
                        headers={'Content-Type':'application/json'})
        return urlopen(request,timeout=30)

    def test_page_and_metadata(self):
        with urlopen(self.base) as response:
            self.assertIn('Phân loại ảnh',response.read().decode())
        with urlopen(self.base+'/api/status') as response:
            self.assertEqual(json.load(response)['train_images'],4860)

    def test_prediction_entry_point(self):
        data=io.BytesIO()
        image=np.random.default_rng(3).integers(0,256,(80,80),dtype='uint8')
        Image.fromarray(image).save(data,format='PNG')
        with self.post(base64.b64encode(data.getvalue()).decode()) as response:
            result=json.load(response)
        self.assertEqual(set(result),{'texture','cnn','fusion'})
        self.assertTrue(set(result.values()) <= {'glioma','meningioma','notumor','pituitary'})

    def test_invalid_and_constant_images(self):
        for raw in [b'invalid image',self.constant_png()]:
            with self.assertRaises(HTTPError) as error:
                self.post(base64.b64encode(raw).decode())
            self.assertEqual(error.exception.code,400)
        with urlopen(self.base+'/api/status') as response:
            self.assertEqual(response.status,200)

    @staticmethod
    def constant_png():
        buffer=io.BytesIO()
        Image.new('L',(48,48),0).save(buffer,format='PNG')
        return buffer.getvalue()


if __name__ == '__main__':
    unittest.main()
