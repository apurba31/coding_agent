class UserService:
    def find_user(self, user_id):
        return lookup(user_id)

def find_user(user_id):
    return UserService().find_user(user_id)
