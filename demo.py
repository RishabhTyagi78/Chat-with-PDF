from google import genai

def main():
    try:
        client = genai.Client(api_key="AIzaSyCLRHOqcLbivI40tUPezyBVyRRJUYAvqOM")

        response = client.models.generate_content(
            model="models/gemini-2.5-flash",   # ✅ EXACT from your list
            contents="Say hello if you are working"
        )

        print("✅ API is working")
        print(response.text)

    except Exception as e:
        print("❌ Failed")
        print(e)

if __name__ == "__main__":
    main()