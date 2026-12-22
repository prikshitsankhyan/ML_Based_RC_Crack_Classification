import tkinter as tk
import os
import threading
import time
from tkinter import filedialog, messagebox
from PIL import Image
from tkinter import ttk
from PIL import Image, ImageTk
from src.pipeline import run_pipeline

class CrackDetectionApp:

    def __init__(self, root):
        self.root = root

        self.root.title("AI Crack Detection System")
        self.root.geometry("1400x850")
        self.root.minsize(1200, 700)

        # ---------------- COLORS ----------------

        self.bg_color = "#121212"
        self.panel_color = "#1e1e1e"
        self.card_color = "#252525"
        self.text_color = "#ffffff"
        self.accent_color = "#00adb5"

        self.root.configure(bg=self.bg_color)

        # Store images
        self.display_images = {}
        self.current_image_path = None
        self.analysis_result = None
        self.create_styles()
        self.create_header()
        self.create_main_area()
        self.create_status_bar()


    # ---------------- STYLE ----------------

    def create_styles(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TButton",
            font=("Segoe UI", 11),
            padding=8,
            background=self.card_color,
            foreground=self.text_color
        )

        style.map(
            "TButton",
            background=[
                ("active", self.accent_color)
            ]
        )

        style.configure(
            "Horizontal.TProgressbar",
            thickness=8
        )


    # ---------------- HEADER ----------------

    def create_header(self):

        header = tk.Frame(
            self.root,
            bg=self.panel_color,
            height=70
        )

        header.pack(
            fill="x"
        )

        title = tk.Label(
            header,
            text="AI-Based Crack Detection & Classification System",
            font=("Segoe UI", 22, "bold"),
            fg=self.text_color,
            bg=self.panel_color
        )

        title.pack(
            pady=18
        )


    # ---------------- MAIN AREA ----------------

    def create_main_area(self):

        main = tk.Frame(
            self.root,
            bg=self.bg_color
        )

        main.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )


        # Sidebar

        self.create_sidebar(main)


        # Workspace

        workspace = tk.Frame(
            main,
            bg=self.bg_color
        )

        workspace.pack(
            side="left",
            fill="both",
            expand=True,
            padx=10
        )


        self.create_image_workspace(workspace)


        # Results Panel

        self.create_results_panel(main)



    # ---------------- SIDEBAR ----------------

    def create_sidebar(self, parent):

        sidebar = tk.Frame(
            parent,
            width=220,
            bg=self.panel_color
        )

        sidebar.pack(
            side="left",
            fill="y"
        )


        heading = tk.Label(
            sidebar,
            text="Controls",
            font=("Segoe UI", 16, "bold"),
            bg=self.panel_color,
            fg=self.text_color
        )

        heading.pack(
            pady=20
        )


        buttons = [
            "Upload Image",
            "Run Analysis",
            "Save Report",
            "Save Annotated Image",
            "Clear",
            "Exit"
        ]


        commands = {
            "Upload Image": self.upload_image,
            "Run Analysis": self.start_analysis,
            "Save Report": self.save_report,
            "Save Annotated Image": self.save_image,
            "Clear": self.clear_workspace,
            "Exit": self.root.destroy
        }


        for text in buttons:

            btn = ttk.Button(
              sidebar,
             text=text,
            command=commands[text]
            )

            btn.pack(
                fill="x",
                padx=20,
                pady=8
            )



    # ---------------- IMAGE WORKSPACE ----------------

    def create_image_workspace(self, parent):

        container = tk.Frame(
            parent,
            bg=self.bg_color
        )

        container.pack(
            fill="both",
            expand=True
        )


        titles = [
            "Original Image",
            "Segmentation",
            "Skeleton",
            "Final Prediction"
        ]


        self.image_labels = {}


        for i, title in enumerate(titles):

            card = tk.Frame(
                container,
                bg=self.card_color,
                bd=1,
                relief="solid"
            )

            card.grid(
                row=i//2,
                column=i%2,
                padx=10,
                pady=10,
                sticky="nsew"
            )


            container.grid_rowconfigure(
                i//2,
                weight=1
            )

            container.grid_columnconfigure(
                i%2,
                weight=1
            )


            label_title = tk.Label(
                card,
                text=title,
                font=("Segoe UI", 13, "bold"),
                fg=self.text_color,
                bg=self.card_color
            )

            label_title.pack(
                pady=5
            )


            img_label = tk.Label(
                card,
                text="No Image",
                fg="gray",
                bg="#000000",
                width=35,
                height=12
            )

            img_label.pack(
                expand=True,
                fill="both",
                padx=10,
                pady=10
            )


            self.image_labels[title] = img_label



    # ---------------- RESULTS PANEL ----------------

    def create_results_panel(self, parent):

        panel = tk.Frame(
            parent,
            width=300,
            bg=self.panel_color
        )

        panel.pack(
            side="right",
            fill="y"
        )


        title = tk.Label(
            panel,
            text="Analysis Results",
            font=("Segoe UI", 17, "bold"),
            fg=self.text_color,
            bg=self.panel_color
        )

        title.pack(
            pady=20
        )


        self.result_values = {}


        results = [
            "Prediction",
            "Confidence",
            "Orientation",
            "Crack Type",
            "Processing Time"
        ]


        for item in results:

            frame = tk.Frame(
                panel,
                bg=self.card_color
            )

            frame.pack(
                fill="x",
                padx=15,
                pady=8
            )


            name = tk.Label(
                frame,
                text=item,
                font=("Segoe UI", 11),
                fg="lightgray",
                bg=self.card_color
            )

            name.pack(
                anchor="w",
                padx=10,
                pady=3
            )


            value = tk.Label(
                frame,
                text="--",
                font=("Segoe UI", 14, "bold"),
                fg=self.accent_color,
                bg=self.card_color
            )

            value.pack(
                anchor="w",
                padx=10,
                pady=3
            )


            self.result_values[item] = value



    # ---------------- STATUS BAR ----------------

    def create_status_bar(self):

        bottom = tk.Frame(
            self.root,
            bg=self.panel_color
        )

        bottom.pack(
            fill="x"
        )


        self.status_label = tk.Label(
            bottom,
            text="Ready",
            fg=self.text_color,
            bg=self.panel_color,
            anchor="w"
        )

        self.status_label.pack(
            side="left",
            padx=10
        )


        self.progress = ttk.Progressbar(
            bottom,
            mode="indeterminate"
        )

        self.progress.pack(
            side="right",
            padx=15,
            pady=5,
            ipadx=50
        )
    def upload_image(self):

        file = filedialog.askopenfilename(
        filetypes=[
            ("Images","*.jpg *.jpeg *.png")
        ]
    )


        if file:

         self.current_image_path = file

         self.show_image(
            "Original Image",
            file
        )

        self.status_label.config(
            text="Image loaded"
        )
    def show_image(self, name, path):

        img = Image.open(path)

        img.thumbnail(
        (400,300)
    )

        photo = ImageTk.PhotoImage(img)


        self.display_images[name] = photo


        self.image_labels[name].config(
        image=photo,
        text=""
    )
    def start_analysis(self):

        if self.current_image_path is None:

            messagebox.showwarning(
            "No Image",
            "Please upload an image first"
        )

        return


        thread = threading.Thread(
            target=self.run_analysis
    )

        thread.start()
    def run_analysis(self):

        try:

            self.status_label.config(
            text="Running analysis..."
            )


            self.progress.start()


            start=time.time()


            result = run_pipeline(
            self.current_image_path
            )


            end=time.time()


            processing=end-start


            self.analysis_result=result


            self.update_results(
            result,
            processing
        )


            self.update_images(
                result
        )


            self.progress.stop()


            self.status_label.config(
                text="Analysis complete"
        )


        except Exception as e:


            self.progress.stop()


            messagebox.showerror(
                "Error",
                str(e)
            )
    def update_results(self,result,processing):


        self.result_values["Prediction"].config(
            text=result.get(
                "prediction",
                    "--"
                )
            )
    


        self.result_values["Confidence"].config(
            text=str(
                result.get(
                    "confidence",
                    "--"
                )
            )
        )


        self.result_values["Orientation"].config(
            text=str(
                result.get(
                    "orientation",
                    "--"
                    )
                )
            )
    


        self.result_values["Crack Type"].config(
            text=result.get(
                "crack_type",
                "--"
            )
        )


        self.result_values["Processing Time"].config(
            text=f"{processing:.2f} sec"
        )
    def update_images(self,result):


        images = {

            "Segmentation":
            result.get("segmentation"),

            "Skeleton":
            result.get("skeleton"),

            "Final Prediction":
            result.get("annotated")

        }


        for name,path in images.items():

            if path and os.path.exists(path):

                self.show_image(
                    name,
                    path
                )
if __name__ == "__main__":

    root = tk.Tk()

    app = CrackDetectionApp(root)

    root.mainloop()