from google import genai

client = genai.Client(api_key="AIzaSyANFvARHyzmT2a-xCJW5YGpCYkayuXWv6Y")

print("Available models:")

# client.models.list() returns a PAGER in v1beta
for model in client.models.list():
    print("-", model.name)
