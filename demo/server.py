"""Offline localhost UI for the saved semantic–visual captioning models."""
from __future__ import annotations
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse
import warnings
import webbrowser

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def decode_image(body):
    if not body or len(body) > MAX_BYTES:
        raise ValueError('Choose an image smaller than 12 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(body)) as image:
                if image.format not in {'JPEG', 'PNG', 'WEBP'}:
                    raise ValueError('Use a JPG, PNG or WebP image.')
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError('Choose an image with fewer than 24 million pixels.')
                image.load()
                return ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('This image could not be opened. Try a JPG, PNG or WebP file under 24 megapixels.') from exc


class CaptionService:
    def __init__(self, device='auto'):
        self.device_requested = device
        self.device = None
        self.lock = threading.Lock()
        self.encoder = None
        self.models = {}
        self.study = read(ASSETS / 'study.json')
        self.samples = [('flowers.jpg', 'Flowers in a vase'), ('bus.jpg', 'Bus beside a building')]
        self.choices = {
            'joint_10k': {'label': 'Joint · 10k study · seed 42', 'variant': 'joint'},
            'visual_10k': {'label': 'Visual-only · 10k study · seed 42', 'variant': 'visual_only'},
        }
        self.default_model = 'joint_10k'

    def verified(self, name):
        path = ASSETS / name
        if digest(path) != self.study['sha256'][name]:
            raise RuntimeError(f'Demo asset failed verification: {name}')
        return path

    def status(self):
        return {'ready': self.encoder is not None, 'device': self.device or 'Loads on first caption',
                'models': [{'id': k, 'label': v['label'], 'variant': v['variant']}
                           for k, v in self.choices.items()],
                'default_model': self.default_model,
                'active_study': {'training_images': 10000, 'validation_images': 1000,
                    'reserved_test_images': 1000, 'test_scored': False, 'seed': 42, 'selected_epoch': 6,
                    'validation_CIDEr': self.study['validation_CIDEr'],
                    'seed_summary': self.study['seed_summary']},
                'steps': 12, 'training_images': 10000, 'validation_images': 1000,
                'reserved_test_images': 1000, 'test_scored': False,
                'sample_selection': 'Selected demo examples for the default 10k model',
                'samples': [{'id': i, 'label': row[1]} for i, row in enumerate(self.samples)]}

    def sample(self, index):
        if index < 0 or index >= len(self.samples):
            raise ValueError('Unknown sample')
        return self.verified(self.samples[index][0]).read_bytes()

    def initialize(self):
        if self.encoder is not None:
            return
        import torch
        from inference import resolve_device, load_bank, ClipEncoder
        from telemetry import EmbeddingProjection
        torch.set_num_threads(4)
        self.device = resolve_device(self.device_requested)
        for name in ('captions.json', 'embeddings.npy', 'clip/config.json',
                     'clip/preprocessor_config.json', 'clip/model.safetensors'):
            self.verified(name)
        self.bank = load_bank(ASSETS)
        self.projection = EmbeddingProjection(self.bank)
        self.encoder = ClipEncoder(ASSETS / 'clip', self.device)

    def caption(self, image, model_id, compare=False, progress=None):
        import numpy as np
        import torch
        from inference import retrieve, load_model, synchronize
        from telemetry import traced_generate
        if model_id not in self.choices:
            raise ValueError('Choose one of the available models.')
        started = time.perf_counter()
        emit = progress or (lambda event: None)
        emit({'type': 'stage', 'stage': 'load', 'message': 'Loading saved local models'})
        selected_choice = self.choices[model_id]
        is_visual = selected_choice['variant'] == 'visual_only'
        self.initialize()
        emit({'type': 'stage', 'stage': 'clip', 'message': 'Encoding the uploaded image with CLIP'})
        patches, pooled = self.encoder.images([image])
        emit({'type': 'stage', 'stage': 'retrieval', 'message': 'Finding five training-caption matches'})
        indices = retrieve(pooled, self.bank['embeddings'], [-1], self.bank['owners'], 5,
                           self.device, stable_ties=True)
        embedding_space = self.projection.project(self.bank, pooled[0], indices[0])
        emit({'type': 'retrieval', 'space': embedding_space, 'used_for_conditioning': not is_visual})
        visual = torch.tensor(patches, device=self.device)
        semantic = torch.tensor(np.array(self.bank['embeddings'][indices]), device=self.device)
        ids = [model_id]
        if compare and not is_visual:
            ids.append('visual_10k')
        results = []
        with torch.inference_mode():
            for key in ids:
                choice = self.choices[key]
                filename = choice['variant'] + '.pt'
                if key not in self.models:
                    model, vocab, provenance = load_model(self.verified(filename), self.device)
                    if model.cfg.variant != choice['variant'] or any(
                            provenance[field] != value for field, value in self.study['provenance'].items()):
                        raise RuntimeError('Model and semantic bank do not match.')
                    self.models[key] = (model, vocab)
                model, vocab = self.models[key]
                uses_semantic = choice['variant'] != 'visual_only'
                emit({'type': 'stage', 'stage': 'fusion' if uses_semantic else 'visual',
                      'message': 'Combining visual and semantic memory' if uses_semantic else 'Using visual memory only'})
                if key == model_id:
                    tokens, trace = traced_generate(model, vocab, visual, semantic, emit)
                else:
                    tokens = model.generate(visual, semantic, steps=12, guidance=1., seed=42)
                results.append({'model_id': key, 'model': choice['label'],
                                'caption': vocab.decode(tokens[0].cpu().tolist()),
                                'checkpoint_sha256': self.study['sha256'][filename],
                                'training_images': 10000})
        synchronize(self.device)
        emit({'type': 'stage', 'stage': 'caption', 'message': 'Caption generation complete'})
        return {'results': results, 'retrieved_training_captions': [self.bank['captions'][int(i)] for i in indices[0]],
                'embedding_space': embedding_space, 'denoising_trace': trace,
                'retrieval_used_for_conditioning': not is_visual,
                'retrieval_bank': self.study['provenance']['retrieval_bank'],
                'elapsed_seconds': round(time.perf_counter()-started, 3), 'device': self.device,
                'steps': 12, 'seed': 42, 'image_size': list(image.size),
                'note': 'Generated captions may contain mistakes. No per-image accuracy or confidence is estimated.'}


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type='application/json'):
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def local_request(self):
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if self.headers.get('Host') not in allowed:
                self.reply(403, {'error': 'Open this page using the local address shown in Terminal.'})
                return False
            origin = self.headers.get('Origin')
            if origin and origin not in {f'http://{host}' for host in allowed}:
                self.reply(403, {'error': 'Requests must come from this local testing page.'})
                return False
            return True

        def do_GET(self):
            if not self.local_request():
                return
            route = urlparse(self.path).path
            assets = {'/': ('index.html', 'text/html; charset=utf-8'),
                      '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                      '/style.css': ('style.css', 'text/css; charset=utf-8'),
                      '/visuals.js': ('visuals.js', 'text/javascript; charset=utf-8')}
            try:
                if route in assets:
                    name, mime = assets[route]
                    self.reply(200, (Path(__file__).parent/name).read_bytes(), mime)
                elif route == '/api/status':
                    self.reply(200, service.status())
                elif route.startswith('/sample/'):
                    self.reply(200, service.sample(int(route.removeprefix('/sample/'))), 'image/jpeg')
                else:
                    self.reply(404, {'error': 'Not found'})
            except (ValueError, IndexError):
                self.reply(404, {'error': 'Sample not found'})
            except Exception:
                import traceback
                traceback.print_exc()
                self.reply(500, {'error': 'Required local project files are unavailable. Check the Terminal log.'})

        def do_POST(self):
            if not self.local_request():
                return
            url = urlparse(self.path)
            if url.path != '/api/caption':
                self.reply(404, {'error': 'Not found'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > MAX_BYTES:
                    self.reply(413, {'error': 'Choose an image smaller than 12 MB.'})
                    return
                self.connection.settimeout(30)
                image = decode_image(self.rfile.read(length))
                query = parse_qs(url.query)
                model = query.get('model', [service.default_model])[0]
                compare = query.get('compare', ['0'])[0] == '1'
                if model not in service.choices:
                    raise ValueError('Unknown model.')
            except (ValueError, TimeoutError) as exc:
                self.reply(400, {'error': str(exc)})
                return
            if not service.lock.acquire(blocking=False):
                self.reply(409, {'error': 'A caption is already being generated. Please try again when it finishes.'})
                return
            try:
                if query.get('stream', ['0'])[0] == '1':
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/x-ndjson')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = True
                    def emit(event):
                        self.wfile.write(json.dumps(event).encode()+b'\n')
                        self.wfile.flush()
                    try:
                        result = service.caption(image, model, compare, progress=emit)
                        emit({'type': 'result', 'data': result})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    except Exception:
                        import traceback
                        traceback.print_exc()
                        emit({'type': 'error', 'error': 'Inference failed. Check the local Terminal log.'})
                else:
                    self.reply(200, service.caption(image, model, compare))
            except Exception:
                import traceback
                traceback.print_exc()
                self.reply(500, {'error': 'The model could not generate a caption. Check Terminal for details, then try again.'})
            finally:
                service.lock.release()
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    service = CaptionService(args.device)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(service))
    server.daemon_threads = True
    address = f'http://127.0.0.1:{server.server_port}'
    print(f'Caption Studio: {address}\nKeep this Terminal open. Press Control-C to stop.\nModels load locally on first caption.', flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
