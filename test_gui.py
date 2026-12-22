import customtkinter as ctk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.geometry("500x300")

label = ctk.CTkLabel(
    app,
    text="Hello World",
    font=("Arial", 30)
)

label.pack(pady=50)

button = ctk.CTkButton(
    app,
    text="Test Button"
)

button.pack()

app.mainloop()