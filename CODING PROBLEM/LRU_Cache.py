class LRUcache():
   def__init__(self,capacity):
      self.n=capacity
      self.cache=[]

   def get(self,key):
     for i in range(len(self.cache)):
       if self.cache[i][0]==key:
         temp=self.cache[i];
         val=self.cache[i][1]
         self.cache.pop(i)
         self.cache.append(temp)
         return val

     return -1

   def put(self,key,val):
     for i in range(len(self.cache)):
       if self.cache[i]==key:
         self.cache.pop(i)
         self.cache.append((key,val))

       if len(self.cache)>=self.n:
           self.cache.pop()

       else:
         self.cache.append((key,val))

