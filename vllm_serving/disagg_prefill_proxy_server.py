# SPDX-License-Identifier: Apache-2.0

import os
import aiohttp
from quart import Quart, make_response, request
import time

AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)

app = Quart(__name__)


async def forward_request(url, data):
    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        headers = {
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"
        }
        async with session.post(url=url, json=data,
                                headers=headers) as response:
            if response.status == 200:
                # if response.headers.get('Transfer-Encoding') == 'chunked':
                if True:
                    async for chunk_bytes in response.content.iter_chunked(
                            1024):
                        yield chunk_bytes
                else:
                    content = await response.read()
                    yield content


@app.route('/v1/completions', methods=['POST'])
async def handle_request():
    try:
        original_request_data = await request.get_json()
        start_time = time.time()  # Added
        prefill_request = original_request_data.copy()
        # change max_tokens = 1 to let it only do prefill
        prefill_request['max_tokens'] = 1

        # finish prefill
        async for _ in forward_request('http://localhost:8150/v1/completions',
                                       prefill_request):
            continue
        prefill_time = time.time() - start_time # Added
        
        # return decode
        generator = forward_request('http://localhost:8160/v1/completions',
                                    original_request_data)
        response = await make_response(generator)
        response.headers['X-Prefill-Duration'] = f"{prefill_time:.4f}"  # Added
        response.headers['Access-Control-Expose-Headers'] = 'X-Prefill-Time'  # Added
        response.timeout = None
        return response

    except Exception as e:
        import sys
        import traceback
        exc_info = sys.exc_info()
        print("Error occurred in disagg prefill proxy server")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))


if __name__ == '__main__':
    app.run(port=8170)
