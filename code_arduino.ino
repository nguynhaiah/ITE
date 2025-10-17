#include <PID_v1.h>
#include <Servo.h>

// ---------------- Encoder ----------------
const int encoder_LFa = 2;
const int encoder_LFb = 4;
const int encoder_RFa = 3;
const int encoder_RFb = 12;

// ---------- Motor (L298) ----------
const int IN1_LF = 5;
const int IN2_LF = 6;
const int IN1_RF = 9;
const int IN2_RF = 10;

// ---------- Ultrasonic + Servo ----------
#define TRIG 7
#define ECHO 8
#define SERVO_PIN 11
Servo servoScan;

// ---------- System parameters ----------
unsigned long lastMilli = 0;
#define LOOPTIME 100   // ms
const byte noCommLoopMax = 10;
unsigned int noCommLoops = 0;

// Robot params
const double radius = 0.032;       
const double wheelbase = 0.18;    
const double encoder_cpr = 5500.0;  
const double min_speed_cmd = 0.1;
const double max_speed = 1.0;
const double speed_to_pwm_ratio = 0.00235;

// Encoder counts
volatile long pos_lf = 0;
volatile long pos_rf = 0;

// Speed variables
double speed_req = 0;
double angular_speed_req = 0;

double speed_req_lf = 0;
double speed_act_lf = 0;
double speed_cmd_lf = 0;

double speed_req_rf = 0;
double speed_act_rf = 0;
double speed_cmd_rf = 0;

int PWM_lf = 0;
int PWM_rf = 0;

// PID params
const double PID_left_front_param[]  = {1.0, 0.0, 0.0};
const double PID_right_front_param[] = {1.0, 0.0, 0.0};

PID PID_lf(&speed_act_lf, &speed_cmd_lf, &speed_req_lf,
           PID_left_front_param[0], PID_left_front_param[1], PID_left_front_param[2], DIRECT);
PID PID_rf(&speed_act_rf, &speed_cmd_rf, &speed_req_rf,
           PID_right_front_param[0], PID_right_front_param[1], PID_right_front_param[2], DIRECT);

#define SCAN_STEP_DEG 1
#define SCAN_DELAY_MS 120
#define SCAN_AVG_COUNT 3
#define SCAN_START_ANGLE 60
#define SCAN_END_ANGLE 120

void setup() {
  Serial.begin(115200);

  pinMode(IN1_LF, OUTPUT); pinMode(IN2_LF, OUTPUT);
  pinMode(IN1_RF, OUTPUT); pinMode(IN2_RF, OUTPUT);
  digitalWrite(IN1_LF, LOW); digitalWrite(IN2_LF, LOW);
  digitalWrite(IN1_RF, LOW); digitalWrite(IN2_RF, LOW);

  pinMode(encoder_LFa, INPUT);
  pinMode(encoder_LFb, INPUT);
  attachInterrupt(digitalPinToInterrupt(encoder_LFa), encoderLeftFrontMotor, RISING);

  pinMode(encoder_RFa, INPUT);
  pinMode(encoder_RFb, INPUT);
  attachInterrupt(digitalPinToInterrupt(encoder_RFa), encoderRightFrontMotor, RISING);

  pinMode(TRIG, OUTPUT);
  pinMode(ECHO, INPUT);
  servoScan.attach(SERVO_PIN);
  servoScan.write(90);

  PID_lf.SetSampleTime(LOOPTIME);
  PID_rf.SetSampleTime(LOOPTIME);
  PID_lf.SetOutputLimits(-max_speed, max_speed);
  PID_rf.SetOutputLimits(-max_speed, max_speed);
  PID_lf.SetMode(AUTOMATIC);
  PID_rf.SetMode(AUTOMATIC);

  lastMilli = millis();
}


void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    parseCommand(cmd);
    noCommLoops = 0;
  }

  if ((millis() - lastMilli) >= LOOPTIME) {
    lastMilli = millis();

    noInterrupts();
    long lf_counts = pos_lf; pos_lf = 0;
    long rf_counts = pos_rf; pos_rf = 0;
    interrupts();

    if (abs(lf_counts) < 5) speed_act_lf = 0;
    else speed_act_lf = ((double)lf_counts / encoder_cpr) * 2.0 * PI * (1000.0 / LOOPTIME) * radius;

    if (abs(rf_counts) < 5) speed_act_rf = 0;
    else speed_act_rf = ((double)rf_counts / encoder_cpr) * 2.0 * PI * (1000.0 / LOOPTIME) * radius;

    PID_lf.Compute();
    PID_rf.Compute();

    PWM_lf = computePWM(speed_req_lf, speed_cmd_lf);
    PWM_rf = computePWM(speed_req_rf, speed_cmd_rf);

    if (noCommLoops >= noCommLoopMax) {
      setMotor(IN1_LF, IN2_LF, 0);
      setMotor(IN1_RF, IN2_RF, 0);
    } else {
      setMotor(IN1_LF, IN2_LF, PWM_lf);
      setMotor(IN1_RF, IN2_RF, PWM_rf);
    }

    unsigned long t = millis();
    Serial.print("s ");
    Serial.print(speed_act_lf, 3);
    Serial.print(" ");
    Serial.print(speed_act_rf, 3);
    Serial.print(" ");
    Serial.println(t);

    noCommLoops++;
    if (noCommLoops == 65535) noCommLoops = noCommLoopMax;
  }
}


void parseCommand(String cmd) {
  if (cmd.startsWith("v ")) {
    cmd.remove(0, 2);
    speed_req = cmd.substring(0, cmd.indexOf(" ")).toFloat();
    angular_speed_req = cmd.substring(cmd.indexOf(" ") + 1).toFloat();

    speed_req_lf = speed_req + angular_speed_req * (wheelbase / 2.0);
    speed_req_rf = speed_req - angular_speed_req * (wheelbase / 2.0);
  }

  else if (cmd.startsWith("u")) {
    scanMap();
  }
}

int computePWM(double req, double pid_out) {
  if (fabs(req) < 0.0001) return 0;
  double control = req;
  if (fabs(control) > 0) control += (control > 0 ? min_speed_cmd : -min_speed_cmd);
  control += pid_out;
  control = constrain(control, -max_speed, max_speed);
  int pwm = (int)round(control / speed_to_pwm_ratio);
  return constrain(pwm, -255, 255);
}

void setMotor(int in1, int in2, int pwm) {
  if (pwm > 0) {
    analogWrite(in1, pwm); digitalWrite(in2, LOW);
  } else if (pwm < 0) {
    digitalWrite(in1, LOW); analogWrite(in2, -pwm);
  } else {
    digitalWrite(in1, LOW); digitalWrite(in2, LOW);
  }
}

void encoderLeftFrontMotor() {
  if (digitalRead(encoder_LFa) == digitalRead(encoder_LFb)) pos_lf--;
  else pos_lf++;
}

void encoderRightFrontMotor() {
  if (digitalRead(encoder_RFa) == digitalRead(encoder_RFb)) pos_rf++;
  else pos_rf--;
}

// --- Ultrasonic ---
float getDistanceCM() {
  digitalWrite(TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG, LOW);
  long duration = pulseIn(ECHO, HIGH, 20000);
  return duration * 0.0343 / 2.0;
}


void scanMap() {
  for (int angle = SCAN_START_ANGLE; angle <= SCAN_END_ANGLE; angle += SCAN_STEP_DEG) {
    servoScan.write(angle);
    delay(SCAN_DELAY_MS);

    float sum = 0;
    int valid = 0;
    for (int i = 0; i < SCAN_AVG_COUNT; i++) {
      float d = getDistanceCM();
      if (d > 2 && d < 400) { sum += d; valid++; }
      delay(30);
    }

    if (valid > 0) {
      float avg = sum / valid;
      unsigned long t = millis();
      Serial.print("u ");
      Serial.print(angle);
      Serial.print(" ");
      Serial.print(avg, 1);
      Serial.print(" ");
      Serial.println(t);
    }
  }
}
