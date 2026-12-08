def retry(max_iter):
  def decorator(func):
    def wrapper(*args,**kwargs):
      for i in range(1,max_iter+1)):
        try:
          return func(*args,**kwargs)

        except exception as e:
          print(f"{i} as {e}")
    return wrapper
return decorator


@retry(max_iter=3)
def api_call():
  print("Calling API...")
    raise ValueError("Network error")

api_call()


#*args take arguments and **kwarrgs take key value pair arguments normal arguments can also pass in the wrapper function but the order shoulbe first normal arguments then * args then **kwargs 
