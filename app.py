
import argparse
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='127.0.0.1', help='WebUI host to bind.')
    parser.add_argument('--port', type=int, default=7860, help='WebUI port to bind.')
    parser.add_argument('--share', action='store_true', help='Enable a public Gradio share link.')
    args = parser.parse_args()
    print('Launching Vevo 2 WebUI')
    from webui import launch_webui
    launch_webui(server_name=args.host, server_port=args.port, share=args.share)