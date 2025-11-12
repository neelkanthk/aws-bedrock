import openai
import json
import os
from dotenv import load_dotenv

load_dotenv()

# Configure OpenAI client for Bedrock
client = openai.OpenAI(
    api_key=os.getenv("BEDROCK_API_KEY"),  # Your Bedrock API key
    base_url=os.getenv("BEDROCK_BASE_URL")
)


def chat_completion(prompt, model="openai.gpt-oss-20b-1:0"):
    """
    Generate chat completion using OpenAI SDK
    """

    # Load the schema JSON
    with open("db_schema.json", "r", encoding="utf-8") as f:
        schema_json = json.load(f)

    # Convert it back to a formatted JSON string
    db_schema = json.dumps(schema_json, indent=2)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": f"""
            You are a highly intelligent SQL query generator. Your role is to:
            1. Analyze the natural language query carefully
            2. Understand the database schema structure
            3. Identify relevant tables, columns, and relationships
            4. Generate correct, optimized SQL queries
            5. Follow standard SQL syntax
            6. Only generate SQL queries that are safe to run (i.e., only SELECT statements)

            Key Guidelines:
            - Use only columns and tables present in the schema
            - Pay attention to data types and constraints
            - Consider foreign key relationships for joins
            - Optimize for performance when possible
            - Return only the SQL query without reasoning, additional text or formatting
            - SQL query must be syntactically correct ans safe to execute
            - Enclose the SQL query within <sql> and </sql> delimiters

            Use following Database Schema to create the SQL query: {db_schema}
        """
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1000,
            temperature=0.7
        )

        return response.choices[0].message.content

    except Exception as e:
        print(f"Error: {e}")
        return None


# Example usage
result = chat_completion("Which customers have placed orders over 500 in the last month?")
print(result)
