import pygame, sys
from pygame.locals import *
from math import sqrt, sin, cos, acos, atan2
from math import sin, cos, pi, exp

# 초기 조건 구현
# 야구공 물리 상수
BALL_MASS = 0.145
BALL_RADIUS = 0.037
GRAVITY = -9.81

# 공기저항!
AIR_DENSITY = 1.225  # 공기 밀도
DRAG_COEFFICIENT = 0.35  # 항력 계수
BALL_AREA = pi*BALL_RADIUS**2 # 야구공 단면적

# 초기 투수 요건
PITCH_DISTANCE = 16.5 # 릴리즈 포인트에서 홈플레이트까지 거리
RELEASE_HEIGHT = 1.8
PITCH_SPEED = 145 / 3.6 # 초기 구속 145를 m/s로 변환
THETA = 0 # 수직 방향 투구 각도
PHI = 0 # 수평 방향 투구 각도
DT = 0.01 # 물리 계산 시간 간격

# 수치적분 방식 선택
INTEGRATION_METHOD = 'rk4'

# 초기 회전 조건
RPM = 2400
SPIN_AXIS = (0,-1,0) # 백스핀

# RPM 조절 범위
RPM_MIN = 0
RPM_MAX = 3500
RPM_STEP = 50

# 구속 조절
SPEED_MIN = 75
SPEED_MAX = 165
SPEED_STEP = 1

# 구종별 초기 설정
PITCH_PRESETS = {
    "Four-seam":{
        "speed": 145,
        "rpm": 2400,
        "spin_axis":(0,-1,0),
        "theta": -2
    },
    "Two-seam":{
        "speed": 142,
        "rpm": 2100,
        "spin_axis":(0,-0.8,-0.6),
        "theta":-1.5
    },
    "Slider":{
        "speed": 135,
        "rpm": 2500,
        "spin_axis":(0.8,0.15,0.6),
        "theta":0.5
    },
    "Curve":{
        "speed":120,
        "rpm": 2600,
        "spin_axis":(0, 1, 0.25),
        "theta":3
    },
    "Changeup":{
        "speed": 128,
        "rpm":1600,
        "spin_axis":(0,-0.55,-0.83),
        "theta":0
    }
}

# 카메라 설정
CAMERA_DISTANCE = 4.0
CAMERA_HEIGHT = 1.5
FOCAL_LENGTH = 800 # 초점 거리

# 홈플레이트 크기
HOME_WIDTH = 0.43
HOME_LENGTH = 0.43

# 스트라이크 높이
STRIKE_TOP = 1.1
STRIKE_BOTTOM = 0.5

# 1. Vector Mathematics - 벡터 계산
# Mathematics_04_Vector Calculus / vectors.py
def add(*vectors):
    return tuple(map(sum,zip(*vectors)))

# 벡터 두 개 차이
def subtract(v1,v2):
    return tuple(v1-v2 for (v1,v2) in zip(v1,v2))

# 벡터 크기
def length(v):
    return sqrt(sum([coord ** 2 for coord in v]))

# 두 벡터 내적
def dot(u,v):
    return sum([coord1 * coord2 for coord1,coord2 in zip(u,v)])

# 벡터에 스칼라 값 곱
def scale(scalar,v):
    return tuple(scalar * coord for coord in v)

# 3차원 외적. 회전축과 공의 속도 벡터 계산에 활용
def cross(u, v):
    ux,uy,uz = u
    vx,vy,vz = v
    return (uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx)

# 벡터를 단위 벡터로.
def unit(v):
    return scale(1./length(v), v)

# 공기저항 계산
def drag_force(v):
    speed = length(v)
    drag = -0.5*AIR_DENSITY*DRAG_COEFFICIENT*BALL_AREA*speed
    return scale(drag, v)

# 마그누스 힘 계산
def magnus(v, rpm, spin_axis):
    speed = length(v)
    # RPM을 각속도로 변환
    omega = scale(2*pi*rpm/60, unit(spin_axis))
    #외적을 이용한 마그누스 힘의 방향
    direction = cross(omega, unit(v))
    #공의 움직임에 영향을 주는 각속도
    active_spin = length(direction)
    if active_spin<1e-9:
        return (0,0,0)
    #회전 매개변수
    spin_factor = BALL_RADIUS*active_spin/speed
    #양력계수
    lift_coefficient = 0.336*(1-exp(-6.041*spin_factor))
    #마그누스 힘의 크기
    mag = 0.5*AIR_DENSITY*lift_coefficient*BALL_AREA*speed**2
    
    return scale(mag, unit(direction))

# 공의 가속도 계산
def acceleration(v, g=GRAVITY, use_drag=True, rpm=0, spin_axis=SPIN_AXIS):
    gravity = (0,0,g)
    # 공기저항 가속도
    if use_drag:
        drag=scale(1/BALL_MASS,drag_force(v))
    else:
        drag=(0,0,0)
    # 마그누스 힘에 의한 가속도
    mag = scale(1/BALL_MASS, magnus(v,rpm,spin_axis))

    return add(gravity, drag, mag)

# 2. Numerical Methods - 오일러 적분
# LectureCode_04_Physics / Lecture_04_EulersMethod.ipynb, 셀 4
# 공기저항과 마그누스 효과를 넣으려면 이후 가변 가속도 방식으로 확장해야 함
def eulers_method(s0,v0,a,total_time,step_count):
    positions = [s0]
    s = s0
    v = v0
    dt = total_time/step_count
    for _ in range(0,step_count):
        s = add(s,scale(dt,v))
        v = add(v,scale(dt,a))
        positions.append(s)
    return positions

# RK4 수치적분
def rk4_method(s,v,dt,g=GRAVITY, use_drag=True, rpm=0, spin_axis=SPIN_AXIS):
    # 시작 지점 속도, 가속도
    k1_s = v
    k1_v = acceleration(v, g, use_drag, rpm, spin_axis)
    # 첫 번째 중간 지점
    v2 = add(v, scale(dt/2, k1_v))
    k2_s = v2
    k2_v = acceleration(v2, g, use_drag, rpm, spin_axis)
    # 두 번째 중간 지점
    v3=add(v,scale(dt/2,k2_v))
    k3_s = v3
    k3_v = acceleration(v3, g, use_drag, rpm, spin_axis)
    # 마지막 지점
    v4 = add(v, scale(dt, k3_v))
    k4_s = v4
    k4_v = acceleration(v4, g, use_drag, rpm, spin_axis)

    # 위치 변호량 계산
    next_s = add(s, scale(dt/6, add(k1_s, scale(2,k2_s), scale(2,k3_s),k4_s)))
    # 속도 변화량 계산
    next_v = add(v, scale(dt/6, add(k1_v, scale(2,k2_v), scale(2,k3_v), k4_v)))

    return next_s, next_v

# 3. Pitch Simulation - 강의의 3차원 포물체 운동
# LectureCode_05_Simulation & Optimization / lecture_05_simulation.ipynb, 셀 20

# 지면의 높이. 아직 야구장 높이나 홈플레이트 조건은 반영X
def flat_ground(x,y):
    return 0

# 초기 속도와 중력만 사용한 원본 3D 궤적 계산
# 홈플레이트에 도달하거나 지면에 닿으면 계산 종료
def trajectory3d(theta, phi, speed=PITCH_SPEED, height = RELEASE_HEIGHT, dt=DT,
                  g=GRAVITY, elevation=flat_ground, pitch_distance=PITCH_DISTANCE,
                  use_drag=True, rpm = 0, spin_axis=SPIN_AXIS, method="euler"):
    # 초기 속도 분해
    vx = speed * cos(pi*theta/180)*cos(pi*phi/180)
    vy = speed * cos(pi*theta/180)*sin(pi*phi/180)
    vz = speed * sin(pi*theta/180)
    # 초기 시간 및 위치
    t, x, y, z = 0, 0, 0, height
    # 시간별 궤적 저장 리스트
    ts, xs, ys, zs = [t], [x], [y], [z]
    # 홈플레이트에 도달하거나 지면에 닿을 때 까지 반복
    while x < pitch_distance and z > elevation(x,y):
        # 현재 위치 및 속도 벡터
        s=(x,y,z)
        v=(vx, vy, vz)
        # rk4 방식
        if method == "rk4":
            next_s, next_v = rk4_method(s,v,dt,g,use_drag,rpm,spin_axis)
            next_x, next_y, next_z = next_s
            vx,vy,vz = next_v

        # 오일러 방식
        elif method == "euler":
            a = acceleration(v,g,use_drag,rpm,spin_axis)
            vx,vy,vz = add(v, scale(dt, a))

            next_x = x+vx*dt
            next_y = y+vy*dt
            next_z = z+vz*dt
        
        #이동 비율
        ratio = 1.0
        # 홈플레이트를 지나치는 경우
        if next_x >= pitch_distance:
            ratio = min(ratio,(pitch_distance-x)/(next_x-x))
        # 지면 통과하는 경우
        ground_distance = z-elevation(x,y)
        next_ground_distance=next_z-elevation(next_x,next_y)
        if next_ground_distance <= 0:
            ratio = min(ratio, ground_distance/(ground_distance-next_ground_distance))
        # 이동 비율에 따른 시간 및 위치 갱신
        t += dt*ratio
        x += (next_x-x) *ratio
        y += (next_y-y)*ratio
        z+=(next_z-z)*ratio

        ts.append(t)
        xs.append(x)
        ys.append(y)
        zs.append(z)

        # 홈플레이트 또는 지면 도달 시 종료
        if ratio <1 or x>= pitch_distance or z<=elevation(x,y):
            break

    return ts, xs, ys, zs

# 구종에 따른 궤적 계산
def pitch_trajectory(selected_pitch, rpm, speed, method):
    pitch=PITCH_PRESETS[selected_pitch]
    return trajectory3d(
        pitch["theta"], PHI, speed=speed/3.6,rpm=rpm, spin_axis=pitch["spin_axis"], method=method
    )

# 홈플레이트
def draw_home(display):
    half_width = HOME_WIDTH / 2
    # 홈플레이트 좌표
    vertices = [
        (PITCH_DISTANCE, -half_width, 0),
        (PITCH_DISTANCE, half_width, 0),
        (PITCH_DISTANCE+HOME_LENGTH/2, half_width, 0),
        (PITCH_DISTANCE+HOME_LENGTH, 0, 0),
        (PITCH_DISTANCE+HOME_LENGTH/2, -half_width, 0)
    ]

    points = []
    for x, y, z in vertices:
        screen_x, screen_y, screen_radius = perspective_projection(display, x, y, z)
        points.append((screen_x,screen_y))
    pygame.draw.polygon(display,(230,230,230),points)

# 스트라이크존
def draw_strike(display):
    half_width = HOME_WIDTH/2
    vertices= [
        (PITCH_DISTANCE, -half_width, STRIKE_TOP),
        (PITCH_DISTANCE, half_width, STRIKE_TOP),
        (PITCH_DISTANCE, half_width, STRIKE_BOTTOM),
        (PITCH_DISTANCE, -half_width, STRIKE_BOTTOM)
    ]
    points=[]
    for x, y, z in vertices:
        screen_x, screen_y, screen_radius = perspective_projection(display, x, y, z)
        points.append((screen_x, screen_y))
    pygame.draw.polygon(display, (255, 255, 255), points, 2)

    # 스트라이크 화면 좌표
    left, top = points[0]
    right, bottom = points[2]
    # 스트라이크 분할
    for i in range(1,3):
        line_x = round(left+(right-left)*i/3)
        line_y = round(top+(bottom-top)*i/3)
        # 세로구분선
        pygame.draw.line(display,(130,150,140), (line_x,top),(line_x,bottom),1)
        # 가로구분선
        pygame.draw.line(display, (130,150,140), (left, line_y), (right, line_y),1)


# 4. Trajectory Results - 강의 궤적 결과 조회
# LectureCode_05_Simulation & Optimization / lecture_05_simulation.ipynb, 셀 4
# 마지막 x좌표와 최종 계산 시간을 가져옵니다.
def landing_position(traj):
    return traj[1][-1]

def hang_time(traj):
    return traj[0][-1]

# 특이사항: max_height()는 강의의 2차원 궤적용이라 제외.
# 3D 궤적에서 높이 z는 traj[3]에 

# 5. Pygame 좌표 변환
# LectureCode_02_2D Game & Graphics / 셀 4
# Pygame의 y축(아래 방향)을 수학 좌표(위 방향)에 맞추는 함수.
def transform_pygame_coordinates (display, x, y):
  return x, display.get_height() - y

def perspective_projection(display,x,y,z):
    # 카메라 x축
    camera_x = PITCH_DISTANCE + CAMERA_DISTANCE
    # 카메라와 야구공 사이의 거리
    distance_to_camera = camera_x - x
    # 거리의 따른 투영 배율
    projection_scale = FOCAL_LENGTH / distance_to_camera
    # 화면 중심 좌표
    center_x=display.get_width()/2
    center_y=display.get_height()/2

    # 좌우 위치와 높이를 화면 좌표로 계산
    screen_x = center_x + y * projection_scale
    screen_y = center_y + (z - CAMERA_HEIGHT) * projection_scale

    # pygame 좌표로 변환
    screen_x, screen_y = transform_pygame_coordinates(display, screen_x, screen_y)

    # 카메라와 가까워질 수록 공 크기 변화
    screen_radius = BALL_RADIUS * projection_scale

    return round(screen_x), round(screen_y), max(1, round(screen_radius))

# 야구장 배경 그리기
def draw_field(display):
    width = display.get_width()
    height = display.get_height()
    # 하늘
    display.fill((24,42,56))
    # 잔디
    pygame.draw.rect(
        display, (41, 77, 58), (0, height//2,width,height-height//2)
    )
    # 투수에서 홈플레이트까지 흙 바닥 좌표
    vertices = [
        (0, -0.45,0), (0,0.45,0),(PITCH_DISTANCE+1, 1.3, 0),(PITCH_DISTANCE+1,-1.3,0)
    ]
    points=[]
    for x,y,z in vertices:
        screen_x,screen_y, screen_radius=perspective_projection(display,x,y,z)
        points.append((screen_x,screen_y))

    pygame.draw.polygon(display,(139,112,86),points)

    # 투수 마운드
    screen_x, screen_y, screen_radius=perspective_projection(display,0,0,0)
    pygame.draw.ellipse(display,(162,134,105),(screen_x-52,screen_y-10,104,20))

# 야구공 지나온 궤적 그리기!!!!
def draw_trajectory(display, xs, ys, zs, pitch_index):
    points = []
    ball_trail = []
    # 현재 공의 위치까지 화면 좌표로 변환
    for i in range(pitch_index+1):
        screen_x, screen_y, screen_radius = perspective_projection(display, xs[i], ys[i], zs[i])
        points.append((screen_x, screen_y))
        # 5개 좌표마다 야구공 잔상 저장
        if i%5 == 0 and i < pitch_index:
            ball_trail.append((screen_x, screen_y,screen_radius))

    # 궤적을 선으로 연결
    if len(points) >= 2:
        pygame.draw.lines(display, (53,110,181), False, points, 2)
    # 야구공 잔상 그리기
    for screen_x, screen_y, screen_radius in ball_trail:
        pygame.draw.circle(display, (100, 140, 180), (screen_x, screen_y), screen_radius, 1)

# 구종 선택 버튼 그리기
def draw_pitch_buttons(display, pitch_buttons, selected_pitch, font):
    for pitch_name, button in pitch_buttons.items():
        # 선택한 구종의 버튼 색상 변경
        if pitch_name == selected_pitch:
            color=(53,110,181)
        else:
            color=(65,65,65)
        pygame.draw.rect(display, color, button)

        # 버튼 구종 이름 표시
        text = font.render(pitch_name,True,(255,255,255))
        text_rect = text.get_rect(center=button.center)

        display.blit(text, text_rect)

# RPM 슬라이드 그리기
def draw_rpm_slider(display, rpm_slider, current_rpm, font):
    # 현재 RPM 표시
    text = font.render(f"RPM: {current_rpm}", True, (255,255,255))
    display.blit(text, (rpm_slider.x, rpm_slider.y-40))

    # 슬라이드 전체 길이
    pygame.draw.line(display, (100,100,100),(rpm_slider.left, rpm_slider.centery), (rpm_slider.right-1, rpm_slider.centery), 6)

    # 현재 RPM에 따른 슬라이드 위치
    ratio = (current_rpm-RPM_MIN)/(RPM_MAX-RPM_MIN)
    slider_x = round(rpm_slider.x+(rpm_slider.width-1)*ratio)
    # 현재 rpm 색상 표시
    pygame.draw.line(
        display,(53,110,181),
        (rpm_slider.left, rpm_slider.centery),
        (slider_x, rpm_slider.centery), 6
    )
    # 슬라이드 손잡이
    pygame.draw.circle(
        display, (255,255,255),
        (slider_x, rpm_slider.centery), 8
    )

def get_rpm(mouse_x, rpm_slider):
    ratio = (mouse_x-rpm_slider.x)/(rpm_slider.width-1)
    # 슬라이드 범위 제한
    ratio = max(0, min(1,ratio))
    rpm = RPM_MIN + ratio*(RPM_MAX-RPM_MIN)

    # 50단위로 조정
    return round(rpm/RPM_STEP)*RPM_STEP

def draw_speed_slider(display, speed_slider, current_speed, font):
    # 현재 구속 표시
    text = font.render(f"구속: {current_speed} km/h", True, (255,255,255))
    display.blit(text, (speed_slider.x, speed_slider.y-40))

    # 슬라이드 전체 길이
    pygame.draw.line(display, (100,100,100),(speed_slider.left, speed_slider.centery), (speed_slider.right-1, speed_slider.centery), 6)

    # 현재 RPM에 따른 슬라이드 위치
    ratio = (current_speed-SPEED_MIN)/(SPEED_MAX-SPEED_MIN)
    slider_x = round(speed_slider.x+(speed_slider.width-1)*ratio)
    # 현재 rpm 색상 표시
    pygame.draw.line(
        display,(53,110,181),
        (speed_slider.left, speed_slider.centery),
        (slider_x, speed_slider.centery), 6
    )
    # 슬라이드 손잡이
    pygame.draw.circle(
        display, (255,255,255),
        (slider_x, speed_slider.centery), 8
    )

def get_speed(mouse_x, speed_slider):
    ratio = (mouse_x-speed_slider.x)/(speed_slider.width-1)
    # 슬라이드 범위 제한
    ratio = max(0, min(1,ratio))
    speed = SPEED_MIN + ratio*(SPEED_MAX-SPEED_MIN)

    # 50단위로 조정
    return round(speed/SPEED_STEP)*SPEED_STEP

# 투구 결과 표시
def draw_pitch_result(display, ts, xs, ys, zs, pitch_index, font):
    # 투구가 끝나기 전에는 표시 x
    if pitch_index < len(ts) - 1:
        return
    traj = (ts,xs,ys, zs)
    # 투구 결과 계산
    flight_time = hang_time(traj)
    horizontal_move = (ys[-1]-ys[0])*100
    final_height = zs[-1]*100
    vertical_drop = (zs[0]-zs[-1])*100
    flight_distance = landing_position(traj)-xs[0]

    # 홈플레이트 도달 여부
    if flight_distance >= PITCH_DISTANCE-0.00000001:
        result = "홈플레이트 도달"
    else:
        result = "지면 도달"

    results =[
        result,
        f"비행시간: {flight_time:.3f} s",
        f"좌우이동: {horizontal_move:+.2f} cm",
        f"최종높이: {final_height:.2f} cm",
        f"전체낙차: {vertical_drop:.2f} cm",
        f"진행거리: {flight_distance:.2f} m"
    ]

    # 결과 표시 배경
    pygame.draw.rect(display,(18,26,32),(12,12,300,198), border_radius=8)

    for i, result_text in enumerate(results):
        text = font.render(result_text, True, (255,255,255))
        display.blit(text, (24,20+i*30))


# 6. Pygame Interface / Main Loop
# 키보드 입력 처리 및 투구 애니메이션
# LectureCode_03_IO Interfaces / 셀 3
# FPS 제한은 LectureCode_02_2D Game & Graphics / 셀 7.
if __name__ == "__main__":
    # 궤적 계산
    selected_pitch = "Four-seam"
    current_rpm = PITCH_PRESETS[selected_pitch]["rpm"]
    current_speed = PITCH_PRESETS[selected_pitch]["speed"]
    current_method = INTEGRATION_METHOD

    ts, xs, ys, zs = pitch_trajectory(selected_pitch, current_rpm, current_speed, current_method)
    pygame.init()

    screen_width = 800
    screen_height = 800
    panel_width = 280
    window = pygame.display.set_mode((screen_width+panel_width, screen_height))

    screen = window.subsurface((0,0,screen_width, screen_height))

    white = pygame.Color(255,255,255)
    black = pygame.Color(0, 0, 0)
    FPS = 60
    fps_clock = pygame.time.Clock()

    loopFinished = False
    
    # 투구 상태
    is_pitching = False
    pitch_index = 0
    elapsed_time = 0.0

    # 투구 재생 속도 및 시간
    playback_speed = 1.0
    elapsed_time = 0.0
    last_frame_time = pygame.time.get_ticks()

    pitch_keys={
        K_1: "Four-seam",
        K_2: "Two-seam",
        K_3: "Slider",
        K_4: "Curve",
        K_5: "Changeup"
    }

    # 버튼 폰트
    font = pygame.font.Font("fonts/NotoSansKR-VF.ttf", 28)
    small_font = pygame.font.Font("fonts/NotoSansKR-VF.ttf", 18)

    # 구종 별 버튼 위치 설정
    pitch_buttons = {}
    for i, pitch_name in enumerate(PITCH_PRESETS):
        pitch_buttons[pitch_name] = pygame.Rect(
            screen_width + 20,
            100+i*52,
            panel_width-40,
            42
        )
    rpm_slider = pygame.Rect(
        screen_width+20, 410, panel_width-40, 24
    )
    rpm_dragging = False

    speed_slider = pygame.Rect(
            screen_width+20, 500, panel_width-40, 24
        )
    speed_dragging = False

    method_buttons={
        "EULER": pygame.Rect(screen_width+20, 560, 115, 42),
        "RK4": pygame.Rect(screen_width+145, 560, 115, 42)
    }

    playback_buttons = {
        "1x": pygame.Rect(screen_width+20, 620, 115, 42),
        "0.25x": pygame.Rect(screen_width+145, 620, 115, 42)
    }

    throw_button = pygame.Rect(screen_width+20, 690, panel_width-40, 48)

    # 아래 이벤트 처리 방식은 실습 원본 그대로. 
    # 현재는 마우스로 선을 그리는 예제이며 RPM 슬라이더가 아님. 수정 필요
    while not loopFinished:
        # 이전 프레임 이후 실제 경과 시간
        current_time = pygame.time.get_ticks()
        frame_dt = (current_time - last_frame_time)/1000
        last_frame_time = current_time
        # 재생 배속에 따른 투구 경과 시간
        if is_pitching:
            elapsed_time += frame_dt*playback_speed
        for event in pygame.event.get():
            next_pitch = None
            next_rpm = None
            next_speed = None
            next_method = None
            if event.type == pygame.QUIT:
                loopFinished = True
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    loopFinished = True
                elif event.key == K_SPACE:
                    is_pitching = True
                    elapsed_time = 0.0
                    pitch_index = 0
                elif event.key in pitch_keys:
                    next_pitch = pitch_keys[event.key]
            # 마우스로 구종 선택
            elif event.type == MOUSEBUTTONDOWN and event.button == 1:
                # rpm slider 클릭
                if rpm_slider.collidepoint(event.pos):
                    rpm_dragging = True
                    next_rpm = get_rpm(event.pos[0], rpm_slider)
                # speed slider 클릭
                elif speed_slider.collidepoint(event.pos):
                    speed_dragging = True
                    next_speed = get_speed(event.pos[0], speed_slider)
                # 구종 버튼 클릭
                else:
                    for pitch_name, button in pitch_buttons.items():
                        if button.collidepoint(event.pos):
                            next_pitch = pitch_name
                            break
                    for method_name, button in method_buttons.items():
                        if button.collidepoint(event.pos):
                            next_method = method_name.lower()
                            break
                    for playback_name, button in playback_buttons.items():
                        if button.collidepoint(event.pos):
                            playback_speed = float(playback_name[:-1])
                            break
                    if throw_button.collidepoint(event.pos):
                        is_pitching = True
                        elapsed_time = 0.0
                        pitch_index = 0

            # 마우스 드래그
            elif event.type == MOUSEMOTION:
                if rpm_dragging:
                    next_rpm = get_rpm(event.pos[0], rpm_slider)
                elif speed_dragging:
                    next_speed = get_speed(event.pos[0], speed_slider)
            # 마우스를 떼면 드래그 종료
            elif event.type == MOUSEBUTTONUP and event.button == 1:
                rpm_dragging = False
                speed_dragging = False
            # 구종 변경 시 기본 rpm 및 구속 적용
            if next_pitch is not None:
                selected_pitch = next_pitch
                next_rpm = PITCH_PRESETS[selected_pitch]["rpm"]
                next_speed = PITCH_PRESETS[selected_pitch]["speed"]
            # 구종, rpm 변경 시 궤적 재계산
            if (next_pitch is not None 
                or (next_rpm is not None and next_rpm != current_rpm)
                or (next_speed is not None and next_speed != current_speed)
                or (next_method is not None and next_method != current_method)):
                if next_rpm is not None:
                    current_rpm = next_rpm
                if next_speed is not None:
                    current_speed = next_speed
                if next_method is not None:
                    current_method = next_method

                ts,xs,ys,zs = pitch_trajectory(selected_pitch, current_rpm, current_speed, current_method)
                is_pitching = False
                pitch_index = 0
                elapsed_time = 0.0

        # 투구 진행
        if is_pitching:
            # 경과 시간에 해당하는 궤적 인덱스 탐색
            while pitch_index < len(ts) - 1:
                if ts[pitch_index +1] <= elapsed_time:
                    pitch_index +=1
                else:
                    break
            # 마지막 궤적이면 투구 종료
            if pitch_index == len(ts)-1:
                is_pitching = False

        # 화면 초기화
        window.fill((25,30,37))
        # 투구 화면 초기화
        draw_field(screen)

        draw_home(screen)
        draw_strike(screen)
        # 투구 궤적 그리기
        draw_trajectory(screen, xs, ys, zs, pitch_index)

        # 조작 패널 제목
        title = font.render("구종 시뮬레이터", True, white)
        window.blit(title,(screen_width+20,20))
        # 구종 선택 안내
        text = small_font.render("구종선택", True, white)
        window.blit(text,(screen_width+20, 60))

        # 조작 방법 안내
        text = small_font.render("1~5: 구종 선택 / ESC: 종료", True, white)
        window.blit(text,(screen_width+20, 755))

        # 구종 버튼 그리기
        draw_pitch_buttons(window, pitch_buttons, selected_pitch, small_font)

        # rpm slider 그리기
        draw_rpm_slider(window, rpm_slider, current_rpm, font)

        # 구속 slider 그리기
        draw_speed_slider(window, speed_slider, current_speed, font)

        # 수치적분 방식 선택 버튼 그리기
        draw_pitch_buttons(window, method_buttons, current_method.upper(), font)

        # 재생 속도 선택 버튼
        draw_pitch_buttons(window, playback_buttons, f"{playback_speed:g}x", font)

        # 투구 버튼 그리기
        draw_pitch_buttons(window, {"투구(SPACE)": throw_button}, "투구(SPACE)",font)
        
        x = xs[pitch_index]
        y = ys[pitch_index]
        z = zs[pitch_index]

        # 포수 시점 좌표 변환
        projection = perspective_projection(screen, x, y, z)

        if projection is not None:
            screen_x, screen_y, screen_radius = projection
            pygame.draw.circle(screen, white, (screen_x, screen_y), screen_radius)

        # 투구 결과 표시
        draw_pitch_result(screen, ts, xs, ys, zs, pitch_index, small_font)
        
        pygame.display.update()
        fps_clock.tick(FPS)

    pygame.quit()
    sys.exit()


# 이후 추가할 기능 (아직 구현하지 않음)
# - drag_force(), magnus_force(), acceleration()
# - rk4_method()
# - 구종별 PITCH_PRESETS, RPM·구속 슬라이더
# - 야구공 궤적의 Pygame 시각화

