import cv2
import numpy as np
import json
import subprocess
import threading
from flask import Flask, request
from flask_socketio import SocketIO
import time
import socket
import sys
import atexit

# --- 설정 변수 ---
VIDEO_PATH = "input.mp4"
MULTICAST_URL = "udp://224.1.1.1:1234"
SERVER_HOST = '0.0.0.0'
USE_SCREEN_SHARE = True
# ‼️ [수정] 12:28 코드의 5000 포트 대신 원래 25000 포트 사용 (통일)
SERVER_PORT = 25000 
CROP_FACTOR = 0.0 # ‼️ [수정] 1.0으로 설정 (좌표 일치)

# --- Flask 및 SocketIO 앱 초기화 ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'a-very-secret-key'
socketio = SocketIO(app, logger=True, engineio_logger=True)

# --- 전역 변수 ---
connected_clients = {}
setup_ready_clients = set()
next_marker_id = 0
ffmpeg_process = None
setup_lock = threading.Lock()

def cleanup():
    global ffmpeg_process
    if ffmpeg_process and ffmpeg_process.poll() is None:
        print("\n🧹 서버 종료 중... FFmpeg 프로세스를 정리합니다.")
        try:
            ffmpeg_process.terminate()
            ffmpeg_process.wait(timeout=5)
            print("✅ FFmpeg 프로세스가 성공적으로 종료되었습니다. (terminate)")
        except subprocess.TimeoutExpired:
            print("⚠️ FFmpeg가 5초 내에 종료되지 않았습니다. 강제 종료(kill)합니다.")
            ffmpeg_process.kill()
            ffmpeg_process.wait()
            print("✅ FFmpeg 프로세스가 강제 종료되었습니다. (kill)")
        except Exception as e:
            print(f"❌ FFmpeg 종료 중 오류 발생: {e}")

atexit.register(cleanup)

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

@socketio.on('connect')
def handle_connect():
    global next_marker_id
    client_sid = request.sid
    if client_sid not in connected_clients:
        connected_clients[client_sid] = {'marker_id': next_marker_id}
        print(f"✅ Client connected: {client_sid}, Reserved Marker ID: {next_marker_id}")
        next_marker_id += 1

@socketio.on('client_ready')
def handle_client_ready():
    client_sid = request.sid
    if client_sid in connected_clients:
        client_info = connected_clients[client_sid]
        marker_id = client_info['marker_id']
        print(f"➡️ Client {client_sid} is ready. Sending assigned Marker ID: {marker_id}")
        socketio.emit('server_command',
                      {'command': 'assign_id', 'marker_id': marker_id},
                      room=client_sid)

@socketio.on('marker_ready')
def handle_marker_ready():
    client_sid = request.sid
    if client_sid in connected_clients:
        print(f"👍 Client {client_sid} (Marker ID {connected_clients[client_sid]['marker_id']}) is ready for capture.")
        setup_ready_clients.add(client_sid)

@socketio.on('disconnect')
def handle_disconnect():
    global setup_ready_clients
    client_sid = request.sid
    if client_sid in connected_clients:
        print(f"❌ Client disconnected: {client_sid}")
        del connected_clients[client_sid]
    if client_sid in setup_ready_clients:
        setup_ready_clients.remove(client_sid)

# ‼️ [핵심] "클러스터링" 로직을 "4-Corner 2D" 로직으로 교체
def analyze_grid_layout(captured_frame, corners, ids):
    print("🔬 마커 분석 시작 (True 4-Corner 2D Mapping, Y-Flipped)...")
    
    if ids is None or len(ids) == 0:
        print("⚠️ 마커가 없습니다.")
        return None

    markers_info = []
    all_corners_list = []
    for i, marker_id in enumerate(ids):
        marker_corners = corners[i][0] 
        markers_info.append({
            'id': int(marker_id[0]),
            'corners': marker_corners 
        })
        all_corners_list.append(marker_corners)

    # --- 1단계: 2D 전체 경계 상자 계산 (X, Y 동일 로직) ---
    try:
        all_points = np.vstack(all_corners_list)
        total_min_x = np.min(all_points[:, 0])
        total_min_y = np.min(all_points[:, 1])
        total_max_x = np.max(all_points[:, 0])
        total_max_y = np.max(all_points[:, 1])
    except ValueError:
        print("🚫 마커 정보가 비어있습니다.")
        return None

    total_wall_width = total_max_x - total_min_x
    total_wall_height = total_max_y - total_min_y

    if total_wall_width == 0 or total_wall_height == 0:
        print("🚫 마커 영역의 크기가 0입니다.")
        return None

    wall_aspect_ratio = float(total_wall_width / total_wall_height)
    print(f"✨ 전체 비디오 월 경계 감지: {total_wall_width}x{total_wall_height} (비율: {wall_aspect_ratio:.2f})")

    # --- 2단계: '전체 경계' 기준 4개 모서리 좌표 계산 ---
    layout = []
    
    for marker_info in markers_info:
        
        normalized_corners = []
        for point in marker_info['corners']:
            # ‼️ X, Y 모두 '전체 너비/높이'로 정규화
            norm_x = (point[0] - total_min_x) / total_wall_width
            norm_y = (point[1] - total_min_y) / total_wall_height
            
            # ‼️ Y축 불일치 문제 해결 (서버에서 Y축 뒤집기)
            flipped_norm_y = norm_y

            normalized_corners.append({'x': float(norm_x), 'y': float(flipped_norm_y)})

        print(f"    📐 마커 ID {marker_info['id']}: 4개 모서리 정규화 완료 (Y-Flipped).")

        layout.append({
            "id": marker_info['id'],
            # ‼️ "relative_rect"가 아닌 "relative_corners" 전송
            "relative_corners": normalized_corners 
        })

    final_json = {"layout": layout, "wall_aspect_ratio": wall_aspect_ratio}
    print("👍 분석 완료! (4-Corner 2D, Y-Flipped)")
    return final_json

def capture_layout_frame(expected_ids):
    print(f"[SETUP] 웹캠 실행. {len(expected_ids)}개의 올바른 마커를 찾습니다...")
    print(f"          찾아야 할 마커 ID: {sorted(list(expected_ids))}")

    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        print("🚫 웹캠을 열 수 없습니다. 카메라 연결을 확인해주세요.")
        return None, None, None

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    captured_frame, final_corners, final_ids = None, None, None

    while True:
        current_expected_ids = {client['marker_id'] for client in connected_clients.values()}
        if not current_expected_ids:
            print("🚫 모든 클라이언트 연결이 끊어져 캡처를 중단합니다.")
            break
            
        ret, frame = cap.read()
        if not ret: break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray_frame)
        
        num_markers_found = len(ids) if ids is not None else 0
        status_text = f"Found {num_markers_found} / {len(current_expected_ids)} markers"
        color = (0, 0, 255) # Red

        if num_markers_found == len(current_expected_ids):
            found_ids = set(ids.flatten())
            if found_ids == current_expected_ids:
                status_text = "All markers VALID! Capturing..."
                color = (0, 255, 0) # Green
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow('Auto Capture & Validation System', frame)
                cv2.waitKey(500) 
                
                print("✅ 모든 마커 ID가 일치합니다. 자동 캡처 완료!")
                captured_frame = frame.copy()
                final_corners = corners
                final_ids = ids
                break
            else:
                status_text = "ID Mismatch! Adjusting..."
                color = (0, 255, 255) # Yellow
                print(f"⚠️ ID 불일치! 찾은 ID: {sorted(list(found_ids))}, 재시도합니다...")

        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow('Auto Capture & Validation System', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            print("📸 수동 캡처 완료! (ID 검증 생략)")
            captured_frame = frame.copy()
            final_corners = corners
            final_ids = ids
            break
        elif key == 27: # ESC
            print("🚫 설정이 사용자에 의해 취소되었습니다.")
            break

    cap.release()
    cv2.destroyAllWindows()
    return captured_frame, final_corners, final_ids

def start_streaming(layout_data):
    global ffmpeg_process
    local_ip = get_local_ip()
    streaming_url = f"{MULTICAST_URL}?localaddr={local_ip}"

    # ---------------------------------------------------------
    # [모드 1] 실시간 화면 공유 (게임 모드)
    # ---------------------------------------------------------
    if USE_SCREEN_SHARE:
        print("\n🎮 [GAME MODE] 윈도우 화면을 실시간으로 송출합니다! (Low Latency)")
        
        # 해상도: 전체 화면 캡처
        # 팁: 렉이 걸리면 윈도우 해상도를 1920x1080으로 맞추고 하세요.
        
        command = [
            'ffmpeg',
            # 1. gdigrab (안전한 CPU 캡처)
            '-f', 'gdigrab',
            '-framerate', '30',
            '-i', 'desktop',
            
            # 2. 지연 제거
            '-fflags', 'nobuffer', '-flags', 'low_delay',
            '-probesize', '32', '-analyzeduration', '0',
            
            # 3. 인코딩 (CPU)
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-tune', 'zerolatency',
            '-pix_fmt', 'yuv420p',
            
            # ‼️ [핵심 변경] Intra-Refresh 대신 Slicing 사용
            '-g', '10',          # 1초에 한 번 키프레임 (화면 복구용)
            
            # 4. 해상도 타협 (정말 빠르길 원하면 주석 해제)
            '-vf', 'scale=720:480', '-sws_flags', 'neighbor',

            # 5. 전송 설정
            '-b:v', '100k', '-bufsize', '5000k',
            '-maxrate', '100k', # 2500k 이상 절대 사용 금지
            '-f', 'mpegts', '-flush_packets', '1',
            f"{MULTICAST_URL}?localaddr={local_ip}&pkt_size=1316&buffer_size=65535"
        ]

    # ---------------------------------------------------------
    # [모드 2] 기존 비디오 파일 재생 (파일 모드)
    # ---------------------------------------------------------
    else:
        try:
            probe_command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                             '-show_entries', 'stream=width,height', '-of', 'json', VIDEO_PATH]
            probe_result = subprocess.check_output(probe_command)
            video_info = json.loads(probe_result)['streams'][0]
            video_width, video_height = video_info['width'], video_info['height']
            video_aspect_ratio = video_width / video_height
        except Exception as e:
            print(f"ffprobe 오류: {e}. 기본 16:9 비율을 사용합니다.")
            video_width, video_height = 1920, 1080
            video_aspect_ratio = 16/9

        wall_aspect_ratio = layout_data.get('wall_aspect_ratio', video_aspect_ratio)
        target_aspect_ratio = video_aspect_ratio + (wall_aspect_ratio - video_aspect_ratio) * CROP_FACTOR
        
        vf_options = []
        if abs(target_aspect_ratio - video_aspect_ratio) > 0.01:
            if target_aspect_ratio > video_aspect_ratio: 
                new_height = int(video_width / target_aspect_ratio)
                vf_options.extend(['-vf', f'crop={video_width}:{new_height}'])
            else: 
                new_width = int(video_height * target_aspect_ratio)
                vf_options.extend(['-vf', f'crop={new_width}:{video_height}'])
        
        mpegts_options = [
            '-mpegts_flags', 'resend_headers',
            '-pat_period', '0.1'
        ]
        
        encoding_options = ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency',
                            '-b:v', '3000k', '-g', '30', '-bufsize', '4000k'] 

        print(f"\n[STREAM] FFMpeg으로 '{VIDEO_PATH}'를 '{streaming_url}'에 송출 시작...")
        
        command = ['ffmpeg', '-re', '-stream_loop', '-1', '-i', VIDEO_PATH] \
                  + vf_options + ['-an'] + encoding_options \
                  + mpegts_options + ['-f', 'mpegts', streaming_url]

    # ---------------------------------------------------------
    # [공통] FFmpeg 실행
    # ---------------------------------------------------------
    ffmpeg_process = subprocess.Popen(command, stdout=subprocess.DEVNULL, 
                                      stderr=subprocess.PIPE, text=True, errors='ignore')

    print("[STREAM] FFmpeg 스트림이 안정화될 때까지 대기 중...")
    try:
        for line in ffmpeg_process.stderr:
            # 게임 모드일 때는 bitrate 정보가 바로 안 뜰 수 있어서 조건 완화
            if 'frame=' in line: 
                print(f"[STREAM] FFmpeg 스트림 감지 완료! (정보: {line.strip()})")
                return 
    except Exception as e:
        print(f"[STREAM] FFmpeg stderr 읽기 중 오류: {e}")
        pass

def run_setup_and_broadcast():
    global ffmpeg_process
    global setup_ready_clients
    
    # 1. 기존 FFmpeg 종료 로직 (동일)
    if ffmpeg_process and ffmpeg_process.poll() is None:
        print("[SETUP] 기존 스트리밍 프로세스를 종료합니다.")
        try:
            ffmpeg_process.kill()
            ffmpeg_process.wait(timeout=5)
        except Exception as e:
            print(f"FFmpeg 종료 오류: {e}")
        ffmpeg_process = None

    # 2. 클라이언트 준비 대기 로직 (동일)
    setup_ready_clients.clear()
    print("\n[SETUP] 모든 클라이언트에게 마커 표시 요청...")
    socketio.emit('server_command', {'command': 'show_marker'})
    
    expected_sids = set(connected_clients.keys())
    if not expected_sids:
        print("🚫 연결된 클라이언트가 없어 설정을 중단합니다.")
        return

    print(f"[SETUP] {len(expected_sids)}개의 클라이언트가 준비될 때까지 대기 중...")
    timeout = 10
    start_wait = time.time()
    
    while setup_ready_clients != expected_sids:
        if time.time() - start_wait > timeout:
            print(f"🚫 시간 초과! {len(setup_ready_clients)}/{len(expected_sids)} 클라이언트만 준비됨.")
            return
        
        current_sids = set(connected_clients.keys())
        if expected_sids != current_sids:
            print(f"\n[SETUP] 대기 중 클라이언트 목록 변경됨. 재확인...")
            expected_sids = current_sids
            setup_ready_clients = setup_ready_clients.intersection(current_sids)
            if not expected_sids:
                return

        socketio.sleep(0.1) 

    print("✅ 모든 클라이언트가 준비되었습니다. 캡처를 시작합니다.")
    
    # 3. 캡처 및 분석 (동일)
    captured_frame, corners, ids = capture_layout_frame(expected_sids)
    
    if captured_frame is None:
        print("🚫 설정이 완료되지 않았습니다.")
        return

    layout_json = analyze_grid_layout(captured_frame, corners, ids)
    if not layout_json:
        print("🚫 레이아웃 분석에 실패하여 설정을 중단합니다.")
        return
    
    # 4. 스트리밍 시작 (동일)
    start_streaming(layout_json)
    
    print("[SETUP] 레이아웃 정보를 클라이언트에 전송합니다...")

    # ‼️ [핵심 수정] 미래 시간 계산 + 게임 모드 플래그 추가
    # 2초 뒤에 시작하도록 설정
    future_play_time = int((time.time() + 2.0) * 1000)

    socketio.emit('server_command', {
        'command': 'start_playback', 
        'data': json.dumps(layout_json),
        
        # [1] 동기화를 위한 미래 시간
        'start_time_ms': future_play_time,
        
        # [2] 버퍼 설정을 위한 게임 모드 여부 (상단 전역변수 참조)
        'is_game_mode': USE_SCREEN_SHARE 
    })
    
    print(f"🚀 명령 전송 완료! (모드: {'🎮게임' if USE_SCREEN_SHARE else '🎬비디오'}, 예약시간: {future_play_time})")

@app.route('/start')
def start_setup():
    if setup_lock.locked():
        print("🚦 이미 설정 프로세스가 진행 중입니다. 잠시 후 다시 시도해주세요.")
        return "<h3>🚦 설정 프로세스가 이미 진행 중입니다. 잠시 후 다시 시도해주세요.</h3>", 429
    
    if not connected_clients:
        return "<h3>⚠️ 연결된 클라이언트가 없습니다. 먼저 스마트폰 앱을 실행해주세요.</h3>", 400
    
    with setup_lock:
        socketio.start_background_task(target=run_setup_and_broadcast)
        
    return "✅ Setup process started! Check your PC screen for a webcam window.", 200

if __name__ == '__main__':
    local_ip = get_local_ip()
    print(f"🚀 서버가 시작되었습니다. http://{local_ip}:{SERVER_PORT}")
    print("      모든 클라이언트가 연결된 후, 웹 브라우저에서 아래 주소로 접속하여 설정을 시작하세요:")
    # ‼️ 12:28 코드의 5000 포트가 아닌 SERVER_PORT(25000) 사용
    print(f"     ➡️     http://{local_ip}:{SERVER_PORT}/start")
    socketio.run(app, host=SERVER_HOST, port=SERVER_PORT, allow_unsafe_werkzeug=True)