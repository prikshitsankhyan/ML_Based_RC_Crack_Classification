"""

AI Based RC Crack Classification GUI

"""

import os
import shutil
import threading
import time
from tkinter import (
    Tk,
    Frame,
    Label,
    Button,
    filedialog,
    messagebox,
)
from tkinter import ttk
from unittest import result

from PIL import Image, ImageTk

from src.pipeline import run_pipeline



class CrackDetectionApp:


    def __init__(self, root):

        self.root = root

        self.root.title(
            "AI Based RC Crack Detection System"
        )

        self.root.geometry(
            "1400x850"
        )

        self.root.minsize(
            1200,
            700
        )


        # -----------------------------
        # Theme
        # -----------------------------

        self.bg = "#0B1220"
        self.panel = "#111827"
        self.card = "#172033"

        self.text = "#F8FAFC"
        self.secondary_text = "#94A3B8"

        self.accent = "#00A8FF"
        self.accent_light = "#00E5FF"

        self.success = "#22C55E"
        self.warning = "#F59E0B"
        self.danger = "#EF4444"

        self.root.configure(
            bg=self.bg
        )


        # -----------------------------
        # Variables
        # -----------------------------

        self.current_image = None

        self.result = None

        self.tk_images = {}


        self.image_labels = {}

        self.result_labels = {}



        self.setup_style()

        self.create_header()

        self.create_main_area()

        self.create_status_bar()

        self.bind_shortcuts()



    # =================================================
    # STYLE
    # =================================================

    def setup_style(self):

        style = ttk.Style()

        style.theme_use(
            "clam"
        )


        style.configure(
            "TButton",
            font=(
                "Segoe UI",
                11
            ),
            padding=8
        )


        style.configure(
            "Horizontal.TProgressbar",
            thickness=8
        )



    # =================================================
    # HEADER
    # =================================================

    def create_header(self):

        header = Frame(
        self.root,
        bg=self.panel,
        height=95
    )

        header.pack(
        fill="x"
    )


        title = Label(
        header,
        text="RC VISION AI",
        font=(
            "Segoe UI",
            26,
            "bold"
        ),
        fg=self.accent,
        bg=self.panel
    )

        title.pack(
        pady=(12,0)
    )


        subtitle = Label(
        header,
        text=(
            "AI Framework for Crack Detection, Orientation Estimation, and Angle-Based Crack Type Classification in Reinforced Concrete Structures\n"
            "CNN + Computer Vision Research Prototype"
        ),
        font=(
            "Segoe UI",
            11
        ),
        fg=self.secondary_text,
        bg=self.panel
    )


        subtitle.pack()
        prepared_by = Label(
        header,
        text="Developed by: Prikshit Sankhyan - Internship Project ",
        font=("Segoe UI", 10, "bold"),
        fg=self.accent,
        bg=self.panel
    )

        prepared_by.pack(pady=(4, 10))

        institution = Label(
        header,
        text="Developed at\nCSIR – Central Building Research Institute (CBRI), Roorkee",
        font=("Segoe UI", 10),
        fg="#94A3B8",
        bg=self.panel,
        justify="center"
        )

        institution.pack(pady=(4, 0))


    # =================================================
    # MAIN AREA
    # =================================================

    def create_main_area(self):

        main = Frame(
            self.root,
            bg=self.bg
        )

        main.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )


        self.create_sidebar(
            main
        )


        workspace = Frame(
            main,
            bg=self.bg
        )


        workspace.pack(
            side="left",
            fill="both",
            expand=True,
            padx=10
        )


        self.create_image_workspace(
            workspace
        )


        self.create_results_panel(
            main
        )



    # =================================================
    # SIDEBAR
    # =================================================

    def create_sidebar(self,parent):

        sidebar = Frame(
        parent,
        width=240,
        bg="#0F172A"
    )

        sidebar.pack(
        side="left",
        fill="y"
    )


        Label(
        sidebar,
        text="CONTROL PANEL",
        font=(
            "Segoe UI",
            14,
            "bold"
        ),
        fg=self.accent,
        bg="#0F172A"
    ).pack(
        pady=25
    )


        buttons = [

        ("📂  Upload Image",
         self.upload_image),

        ("⚡  Run Analysis",
         self.start_analysis),

        ("📄  Save Report",
         self.save_report),

        ("💾  Save Result",
         self.save_image),

        ("🗑  Clear",
         self.clear_workspace),

        ("❌  Exit",
         self.root.destroy)

    ]


        for text,command in buttons:


            btn = Button(
            sidebar,
            text=text,
            command=command,
            font=("Segoe UI", 11, "bold"),
            fg="#1E293B",   # Dark text
            bg="#C9CDD3",          # Light button
            activebackground="#3B82F6",
            activeforeground="white",
            relief="flat",
            bd=0,
            padx=10,
            pady=10
)
        


            btn.pack(
            fill="x",
            padx=18,
            pady=7
        )


    # Model information card

        info = Frame(
        sidebar,
        bg=self.card
    )

        info.pack(
        side="bottom",
        fill="x",
        padx=15,
        pady=20
    )


        Label(
            info,
            text=(
            "MODEL INFO\n\n"
            "CNN Classifier\n"
            "OpenCV Pipeline\n"
            "PCA Orientation"
        ),
        justify="left",
        fg=self.secondary_text,
        bg=self.card,
        font=(
            "Segoe UI",
            10
        )
        ).pack(
        padx=10,
        pady=10
        )



    # =================================================
    # IMAGE WORKSPACE
    # =================================================

    def create_image_workspace(self,parent):

        container = Frame(
            parent,
            bg=self.bg
        )


        container.pack(
            fill="both",
            expand=True
        )


        names = [

            "Original Image",
            "Segmentation",
            "Skeleton",
            "Final Prediction"

        ]


        for i,name in enumerate(names):

            card = Frame(
                container,
                bg=self.card,
                bd=1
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


            Label(
                card,
                text=name,
                fg=self.text,
                bg=self.card,
                font=(
                    "Segoe UI",
                    13,
                    "bold"
                )
            ).pack(
                pady=5
            )


            img = Label(
                card,
                text="No Image",
                fg="gray",
                bg="black"
            )


            img.pack(
                expand=True,
                fill="both",
                padx=10,
                pady=10
            )


            self.image_labels[name]=img



    # =================================================
    # RESULTS PANEL
    # =================================================

    def create_results_panel(self,parent):

        panel = Frame(
            parent,
            width=300,
            bg=self.panel
        )


        panel.pack(
            side="right",
            fill="y"
        )


        Label(
            panel,
            text="Analysis Results",
            fg=self.text,
            bg=self.panel,
            font=(
                "Segoe UI",
                17,
                "bold"
            )
        ).pack(
            pady=20
        )


        fields = [

            "Prediction",
            "Confidence",
            "Orientation",
            "Crack Type",

            "Average Width",
            "Maximum Width",
            "Minimum Width",

            "Crack Length",

            "Processing Time"

        ]


        for field in fields:


            box=Frame(
                panel,
                bg=self.card
            )


            box.pack(
                fill="x",
                padx=15,
                pady=8
            )


            Label(
                box,
                text=field,
                fg="lightgray",
                bg=self.card
            ).pack(
                anchor="w",
                padx=10
            )


            value=Label(
                box,
                text="--",
                fg=self.accent,
                bg=self.card,
                font=(
                    "Segoe UI",
                    14,
                    "bold"
                )
            )


            value.pack(
                anchor="w",
                padx=10,
                pady=5
            )


            self.result_labels[field]=value
        print(self.result_labels.keys())



    # =================================================
    # STATUS BAR
    # =================================================

    def create_status_bar(self):

        bar=Frame(
            self.root,
            bg=self.panel
        )


        bar.pack(
            fill="x"
        )


        self.status=Label(
            bar,
            text="Ready",
            fg=self.text,
            bg=self.panel
        )


        self.status.pack(
            side="left",
            padx=10
        )


        self.progress=ttk.Progressbar(
            bar,
            mode="indeterminate"
        )


        self.progress.pack(
            side="right",
            padx=15,
            pady=5
        )
    # =================================================
    # IMAGE UPLOAD
    # =================================================

    def upload_image(self):

        path = filedialog.askopenfilename(
            filetypes=[
                (
                    "Image Files",
                    "*.jpg *.jpeg *.png"
                )
            ]
        )


        if path:

            self.current_image = path


            self.display_image(
                "Original Image",
                path
            )


            self.status.config(
                text="Image loaded"
            )



    # =================================================
    # START ANALYSIS THREAD
    # =================================================

    def start_analysis(self):

        if self.current_image is None:

            messagebox.showwarning(
                "No Image",
                "Please upload an image first"
            )

            return


        thread = threading.Thread(
            target=self.run_analysis
        )


        thread.start()



    # =================================================
    # RUN PIPELINE
    # =================================================

    def run_analysis(self):

        try:

            self.status.config(
                text="Running analysis..."
            )


            self.progress.start()


            result = run_pipeline(
                self.current_image
            )

            print(result)


            self.result = result



            self.root.after(
                0,
                lambda:
                self.update_results(result)
            )


            self.root.after(
                0,
                lambda:
                self.update_images(result)
            )


            self.root.after(
                0,
                lambda:
                self.analysis_finished()
            )


        except Exception as e:


            self.root.after(
                0,
                lambda:
                messagebox.showerror(
                    "Pipeline Error",
                    str(e)
                )
            )


            self.root.after(
                0,
                lambda:
                self.progress.stop()
            )



    # =================================================
    # FINISH CALLBACK
    # =================================================

    def analysis_finished(self):

        self.progress.stop()


        self.status.config(
            text="Analysis completed"
        )



    # =================================================
    # UPDATE RESULT DASHBOARD
    # =================================================

    def update_results(self,result):


        self.result_labels[
            "Prediction"
        ].config(
            text=result["prediction"]
        )


        self.result_labels[
            "Confidence"
        ].config(
            text=f"{result['confidence']:.2f}%"
        )


        self.result_labels[
            "Orientation"
        ].config(
            text=f"{result['orientation']:.2f}°"
        )


        self.result_labels[
            "Crack Type"
        ].config(
            text=result["crack_type"]
        )
        self.result_labels[
            "Average Width"
        ].config(
            text=f"{result['average_width']:.2f} mm"
        )

        self.result_labels[
            "Maximum Width"
        ].config(
            text=f"{result['maximum_width']:.2f} mm"
        )

        self.result_labels[
            "Minimum Width"
        ].config(
            text=f"{result['minimum_width']:.2f} mm"
        )

        self.result_labels[
            "Crack Length"
        ].config(
            text=f"{result['crack_length']:.2f} mm"
        )





        self.result_labels[
            "Processing Time"
        ].config(
            text=f"{result['time']:.2f} sec"
        )



    # =================================================
    # UPDATE IMAGES
    # =================================================

    def update_images(self,result):


        images={

            "Segmentation":
            result["segmentation"],


            "Skeleton":
            result["skeleton"],


            "Final Prediction":
            result["final"]

        }


        for name,path in images.items():


            if path and os.path.exists(path):

                self.display_image(
                    name,
                    path
                )



    # =================================================
    # IMAGE DISPLAY
    # =================================================

    def display_image(self,name,path):

        img=Image.open(
            path
        )


        img.thumbnail(
            (450,300)
        )


        photo=ImageTk.PhotoImage(
            img
        )


        self.tk_images[name]=photo


        self.image_labels[name].config(
            image=photo,
            text=""
        )        
        # =================================================
    # SAVE REPORT
    # =================================================

    def save_report(self):

        if self.result is None:

            messagebox.showwarning(
                "No Report",
                "Run analysis first"
            )

            return


        file = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[
                ("Text File", "*.txt")
            ]
        )


        if file:

            with open(
                file,
                "w"
            ) as f:

                f.write(
                    "AI Crack Detection Report\n"
                )

                f.write(
                    "=========================\n\n"
                )

                f.write(
                    f"Prediction : {self.result['prediction']}\n"
                )

                f.write(
                    f"Confidence : {self.result['confidence']:.2f}%\n"
                )

                f.write(
                    f"Orientation : {self.result['orientation']:.2f} degree\n"
                )

                f.write(
                    f"Crack Type : {self.result['crack_type']}\n"
                )
                f.write(
                    f"Average Width : {self.result['average_width']:.2f} mm\n"
                )

                f.write(
                    f"Maximum Width : {self.result['maximum_width']:.2f} mm\n"
                )

                f.write(
                    f"Minimum Width : {self.result['minimum_width']:.2f} mm\n"
                )

                f.write(
                    f"Crack Length : {self.result['crack_length']:.2f} mm\n"
                )


                f.write(
                    f"Processing Time : {self.result['time']:.2f} sec\n"
                )


            self.status.config(
                text="Report saved"
            )



    # =================================================
    # SAVE ANNOTATED IMAGE
    # =================================================

    def save_image(self):

        if self.result is None:

            messagebox.showwarning(
                "No Image",
                "Run analysis first"
            )

            return


        source = self.result["final"]


        if not os.path.exists(source):

            messagebox.showerror(
                "Error",
                "Annotated image not found"
            )

            return



        destination = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png")
            ]
        )


        if destination:

            shutil.copy(
                source,
                destination
            )


            self.status.config(
                text="Annotated image saved"
            )



    # =================================================
    # CLEAR WORKSPACE
    # =================================================

    def clear_workspace(self):


        for label in self.image_labels.values():

            label.config(
                image="",
                text="No Image"
            )


        for label in self.result_labels.values():

            label.config(
                text="--"
            )


        self.tk_images.clear()

        self.current_image=None

        self.result=None


        self.status.config(
            text="Workspace cleared"
        )



    # =================================================
    # KEYBOARD SHORTCUTS
    # =================================================

    def bind_shortcuts(self):

        self.root.bind(
            "<Control-o>",
            lambda event: self.upload_image()
        )


        self.root.bind(
            "<Control-r>",
            lambda event: self.start_analysis()
        )


        self.root.bind(
            "<Control-s>",
            lambda event: self.save_report()
        )


        self.root.bind(
            "<Control-q>",
            lambda event: self.root.destroy()
        )
if __name__ == "__main__":

    root = Tk()

    app = CrackDetectionApp(root)

    root.mainloop()