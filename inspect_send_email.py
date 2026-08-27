from dotenv import load_dotenv
load_dotenv()
from src.tools.email_tool import send_email
print('send_email type', type(send_email))
print('has invoke', hasattr(send_email,'invoke'))
print('has func', hasattr(send_email,'func'))
print('func', getattr(send_email,'func',None))
print('func type', type(getattr(send_email,'func',None)))
print('signature', send_email.func.__code__.co_varnames if hasattr(send_email,'func') else 'none')
