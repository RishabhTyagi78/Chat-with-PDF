from google import genai

def main():
    api_key = "AIzaSyANFvARHyzmT2a-xCJW5YGpCYkayuXWv6Y"
    client = genai.Client(api_key=api_key)

    text = "This is a test embedding with Gemini."

    # Your SDK uses keyword arguments
    result = client.models.embed_content(
        model="models/text-embedding-004",
        contents=[text]
    )

    # Your SDK returns objects, not dicts
    embedding = result.embeddings[0].values

    print("Embedding length:", len(embedding))
    print("First 10 values:", embedding[:10])

if __name__ == "__main__":
    main()
