from dotenv import load_dotenv
load_dotenv()
from src.tools.email_tool import send_email
result = send_email.invoke({'to_address': 'test@example.com', 'subject': 'Mailtrap test', 'body': 'Hello from Rag chatbot test'})
print('RESULT:', result)
