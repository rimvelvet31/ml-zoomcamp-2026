from PIL import Image
from lambda_function import session, prepare_image   # reuse the loaded model + preprocessing

tensor = prepare_image(Image.open("sample.jpeg").convert("RGB"))

output = session.run(["output"], {"input": tensor})[0]  # [0] = first (only) requested output
print(output, output.shape)        # expect shape (1, 1)
print(round(float(output[0, 0]), 3))  # Q4 answer