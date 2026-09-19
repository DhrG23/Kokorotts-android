# main.py  (phone APK entry point)
import threading
import uvicorn
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.clock import Clock
from server import app, EditableServer


class RemoteTTSApp(App):
    def build(self):
        self.server_inst = None

        layout = BoxLayout(orientation='vertical', padding=20)
        self.status_label = Label(text="Server Offline", font_size='20sp')
        self.clients_label = Label(text="WS Clients: 0", font_size='16sp')
        self.state_label = Label(text="State: stopped", font_size='16sp')
        layout.add_widget(self.status_label)
        layout.add_widget(self.clients_label)
        layout.add_widget(self.state_label)

        self.start_server()
        Clock.schedule_interval(self.update_ui, 0.5)

        return layout

    def start_server(self, *args):
        config = uvicorn.Config(app, host="0.0.0.0", port=5000, log_level="info")
        self.server_inst = EditableServer(config)
        threading.Thread(target=self.server_inst.run, daemon=True).start()
        self.status_label.text = "Server Online: Port 5000"

    def update_ui(self, dt):
        self.clients_label.text = f"WS Clients: {len(app.ws_clients)}"
        self.state_label.text   = f"State: {app.playback_state}"


if __name__ == "__main__":
    RemoteTTSApp().run()
