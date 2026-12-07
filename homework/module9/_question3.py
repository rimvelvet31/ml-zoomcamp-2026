from PIL import Image
from lambda_function import prepare_image   # reuse the handler's exact preprocessing

img = Image.open("sample.jpeg").convert("RGB")  # load + force RGB
tensor = prepare_image(img)

print(tensor.shape)                    # expect (1, 3, 200, 200)
print(round(float(tensor[0, 0, 0, 0]), 3))  # Q3 answer