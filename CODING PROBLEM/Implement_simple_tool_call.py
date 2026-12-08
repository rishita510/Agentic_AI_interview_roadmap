from openai import OpenAI
import json

def add(a,b):
  return a+b


client=OpenAI()

tools=[{
 
        "type": "function",
        "name": "multiply",
        "description": "Multiply two numbers",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"}
            },
            "required": ["a", "b"],
            "additionalProperties": False
        },
        "strict": True
    
  
}]

response = client.responses.create(
    model="gpt-4.1-mini",
    input="What is 25 multiplied by 4?",
    tools=tools
)


for item in response.output:
    if item.type == "function_call":
        args = json.loads(item.arguments)

        if item.name == "multiply":
            result = multiply(**args)
            print("Tool result:", result)
