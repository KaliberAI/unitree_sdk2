// G1 arm motion replayer.
//
// Loads a binary file recorded by g1_arm_record and plays it back through
// the rt/arm_sdk high-level arm overlay. Legs stay under sport_mode — only
// arm and waist joints are overridden.
//
// Replay sequence:
//   1. Engage   (2 s) — weight ramps 0 → 1, arms ease toward first frame
//   2. Playback       — every frame replayed at original sample rate
//   3. Hold           — freezes on last frame until Ctrl+C  (default)
//      OR Release (2 s) — weight ramps 1 → 0, sport_mode resumes authority
//
// Usage:
//   g1_arm_replay <network_interface> <input_file> [--no-hold]
//
// Examples:
//   ./g1_arm_replay eth0 wave.bin            # replay then hold (default)
//   ./g1_arm_replay eth0 wave.bin --no-hold  # replay then release

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <csignal>
#include <string>
#include <thread>
#include <vector>

// Set by SIGINT (Ctrl+C) to trigger a clean release from hold mode
static std::atomic<bool> g_shutdown{false};
static void SigintHandler(int) { g_shutdown.store(true); }

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

static const std::string kTopicArmSDK = "rt/arm_sdk";
static const std::string kTopicState  = "rt/lowstate";

// Joint index enum matching the G1 motor ordering in LowState/LowCmd.
enum JointIndex {
    kLeftHipPitch = 0,
    kLeftHipRoll,
    kLeftHipYaw,
    kLeftKnee,
    kLeftAnkle,
    kLeftAnkleRoll,

    kRightHipPitch,
    kRightHipRoll,
    kRightHipYaw,
    kRightKnee,
    kRightAnkle,
    kRightAnkleRoll,

    kWaistYaw,
    kWaistRoll,
    kWaistPitch,

    kLeftShoulderPitch,
    kLeftShoulderRoll,
    kLeftShoulderYaw,
    kLeftElbow,
    kLeftWristRoll,
    kLeftWristPitch,
    kLeftWristYaw,

    kRightShoulderPitch,
    kRightShoulderRoll,
    kRightShoulderYaw,
    kRightElbow,
    kRightWristRoll,
    kRightWristPitch,
    kRightWristYaw,

    // arm_sdk uses this slot to carry the blending weight [0, 1]
    kNotUsedJoint,
    kNotUsedJoint1,
    kNotUsedJoint2,
    kNotUsedJoint3,
    kNotUsedJoint4,
    kNotUsedJoint5
};

// The 17 joints replayed (7 left arm + 7 right arm + 3 waist).
static const std::array<JointIndex, 17> kArmJoints = {
    JointIndex::kLeftShoulderPitch,  JointIndex::kLeftShoulderRoll,
    JointIndex::kLeftShoulderYaw,    JointIndex::kLeftElbow,
    JointIndex::kLeftWristRoll,      JointIndex::kLeftWristPitch,
    JointIndex::kLeftWristYaw,
    JointIndex::kRightShoulderPitch, JointIndex::kRightShoulderRoll,
    JointIndex::kRightShoulderYaw,   JointIndex::kRightElbow,
    JointIndex::kRightWristRoll,     JointIndex::kRightWristPitch,
    JointIndex::kRightWristYaw,
    JointIndex::kWaistYaw,
    JointIndex::kWaistRoll,
    JointIndex::kWaistPitch
};

constexpr int   kNumJoints     = 17;
constexpr float kKp            = 60.f;
constexpr float kKd            = 1.5f;
constexpr float kMaxJointVel   = 0.5f;   // rad/s — caps inter-frame step size
constexpr float kRampDuration  = 2.0f;   // seconds for engage / release ramp

// ─── Binary file format (must match g1_arm_record) ─────────────────────────
// Offset  Size   Field
//  0       4     magic      = 0x47314152 ("G1AR")
//  4       4     num_joints (uint32)
//  8       4     dt         (float, seconds per frame)
// 12       4     num_frames (uint32)
// 16      4 * num_joints * num_frames   frame data, row-major (float32)
// ──────────────────────────────────────────────────────────────────────────

constexpr uint32_t kFileMagic = 0x47314152u;

struct FileHeader {
    uint32_t magic;
    uint32_t num_joints;
    float    dt;
    uint32_t num_frames;
};

bool LoadRecording(const std::string& path,
                   std::vector<std::array<float, kNumJoints>>& frames,
                   float& dt) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Cannot open file: " << path << "\n";
        return false;
    }
    FileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (hdr.magic != kFileMagic) {
        std::cerr << "Invalid file: magic number mismatch.\n";
        return false;
    }
    if (hdr.num_joints != kNumJoints) {
        std::cerr << "Joint count mismatch: file=" << hdr.num_joints
                  << " expected=" << kNumJoints << "\n";
        return false;
    }
    dt = hdr.dt;
    frames.resize(hdr.num_frames);
    for (auto& frame : frames) {
        f.read(reinterpret_cast<char*>(frame.data()),
               kNumJoints * sizeof(float));
    }
    if (!f) {
        std::cerr << "File read error (file may be truncated).\n";
        return false;
    }
    return true;
}

int main(int argc, char const* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0]
                  << " <network_interface> <input_file> [--no-hold]\n"
                  << "  Default: freeze on last frame after replay (Ctrl+C to release).\n"
                  << "  --no-hold: release arm control immediately after replay.\n"
                  << "Example: " << argv[0] << " eth0 wave.bin\n";
        return -1;
    }

    const std::string network_interface = argv[1];
    const std::string filepath          = argv[2];

    // Hold is the default; pass --no-hold to release immediately after replay
    bool hold_after_replay = true;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-hold") hold_after_replay = false;
    }

    // Load recording before initialising DDS so we fail fast on bad files
    std::vector<std::array<float, kNumJoints>> frames;
    float dt = 0.02f;
    if (!LoadRecording(filepath, frames, dt)) return -1;

    float total_sec = static_cast<float>(frames.size()) * dt;
    std::cout << "Loaded " << frames.size() << " frames ("
              << total_sec << " s, dt=" << dt << " s).\n";

    const float kMaxJointDelta = kMaxJointVel * dt;

    unitree::robot::ChannelFactory::Instance()->Init(0, network_interface);

    // Publisher: arm_sdk overlay — legs remain under sport_mode control
    using LowCmd  = unitree_hg::msg::dds_::LowCmd_;
    using LowState = unitree_hg::msg::dds_::LowState_;

    unitree::robot::ChannelPublisherPtr<LowCmd> pub;
    pub.reset(new unitree::robot::ChannelPublisher<LowCmd>(kTopicArmSDK));
    pub->InitChannel();

    // Subscriber: snapshot of current joint positions used during ramp-in
    LowState state_msg{};
    std::mutex state_mutex;
    unitree::robot::ChannelSubscriberPtr<LowState> sub;
    sub.reset(new unitree::robot::ChannelSubscriber<LowState>(kTopicState));
    sub->InitChannel(
        [&](const void* msg) {
            auto s = reinterpret_cast<const LowState*>(msg);
            std::lock_guard<std::mutex> lk(state_mutex);
            memcpy(&state_msg, s, sizeof(LowState));
        }, 1);

    std::cout << "Waiting for lowstate..." << std::flush;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::cout << " OK\n";

    // Read current arm positions — used as the starting point for ramp-in
    std::array<float, kNumJoints> jpos_des{};
    {
        std::lock_guard<std::mutex> lk(state_mutex);
        for (int i = 0; i < kNumJoints; ++i) {
            jpos_des[i] = state_msg.motor_state().at(kArmJoints[i]).q();
        }
    }

    auto period = std::chrono::milliseconds(static_cast<int>(dt * 1000.f));
    LowCmd cmd{};

    // Fills arm joint fields and publishes with the given blending weight
    auto publish = [&](float weight) {
        cmd.motor_cmd().at(JointIndex::kNotUsedJoint).q(weight);
        for (int j = 0; j < kNumJoints; ++j) {
            cmd.motor_cmd().at(kArmJoints[j]).q(jpos_des[j]);
            cmd.motor_cmd().at(kArmJoints[j]).dq(0.f);
            cmd.motor_cmd().at(kArmJoints[j]).kp(kKp);
            cmd.motor_cmd().at(kArmJoints[j]).kd(kKd);
            cmd.motor_cmd().at(kArmJoints[j]).tau(0.f);
        }
        pub->Write(cmd);
    };

    // Install signal handler so Ctrl+C triggers a clean release from hold
    std::signal(SIGINT, SigintHandler);

    std::cout << "Press ENTER to begin replay...\n";
    std::cin.get();

    // Phase 1: Engage — ramp weight 0 → 1 while easing toward the first frame.
    // Prevents a sudden jerk when arm_sdk takes over from sport_mode.
    std::cout << "Engaging arm control (" << kRampDuration << " s)...\n";
    int ramp_steps = static_cast<int>(kRampDuration / dt);
    for (int i = 0; i < ramp_steps; ++i) {
        float weight = static_cast<float>(i + 1) / ramp_steps;
        for (int j = 0; j < kNumJoints; ++j) {
            jpos_des[j] += std::clamp(
                frames[0][j] - jpos_des[j], -kMaxJointDelta, kMaxJointDelta);
        }
        publish(weight);
        std::this_thread::sleep_for(period);
    }

    // Phase 2: Playback — step through frames at the recorded sample rate.
    std::cout << "Replaying " << frames.size() << " frames...\n";
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        if (fi % 50 == 0) {
            std::cout << "  frame " << fi << "/" << frames.size() << "\r"
                      << std::flush;
        }
        // Velocity clamp prevents large instantaneous jumps between frames
        for (int j = 0; j < kNumJoints; ++j) {
            jpos_des[j] += std::clamp(
                frames[fi][j] - jpos_des[j], -kMaxJointDelta, kMaxJointDelta);
        }
        publish(1.f);
        std::this_thread::sleep_for(period);
    }
    std::cout << "\n";

    // Phase 3a: Hold — keep publishing the last frame until Ctrl+C.
    if (hold_after_replay) {
        // jpos_des already contains the last replayed frame
        for (int j = 0; j < kNumJoints; ++j) {
            jpos_des[j] = frames.back()[j];
        }
        std::cout << "Holding last position. Press Ctrl+C to release.\n";
        while (!g_shutdown.load()) {
            publish(1.f);
            std::this_thread::sleep_for(period);
        }
        std::cout << "\nCtrl+C received — releasing arm control.\n";
    }

    // Phase 3b: Release — ramp weight 1 → 0, returning authority to sport_mode.
    std::cout << "Releasing arm control (" << kRampDuration << " s)...\n";
    for (int i = ramp_steps - 1; i >= 0; --i) {
        float weight = static_cast<float>(i) / ramp_steps;
        publish(weight);
        std::this_thread::sleep_for(period);
    }

    // Final publish with weight = 0 to ensure a clean handoff
    cmd.motor_cmd().at(JointIndex::kNotUsedJoint).q(0.f);
    pub->Write(cmd);

    std::cout << "Done. Control returned to sport_mode.\n";
    return 0;
}
