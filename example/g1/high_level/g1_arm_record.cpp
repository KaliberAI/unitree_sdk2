// G1 arm motion recorder with kinesthetic teaching.
//
// Engages rt/arm_sdk in zero-stiffness (damping-only) mode so the arms become
// backdrivable — you can physically pose them by hand. Meanwhile the legs
// remain under sport_mode and the robot stays balanced.
//
// Subscribes to rt/lowstate to capture the actual joint positions at 50 Hz
// and saves them to a .seq file (YAML, same format as motion.seq) that
// g1_arm_replay can play back.
//
// Usage:
//   g1_arm_record <network_interface> <output_file>
//
// Example:
//   ./g1_arm_record eth0 wave.seq

#include <yaml-cpp/yaml.h>

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

static const std::string kTopicArmSDK = "rt/arm_sdk";
static const std::string kTopicState  = "rt/lowstate";

static std::atomic<bool> g_shutdown{false};
static void SigintHandler(int) { g_shutdown.store(true); }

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

// The 17 joints recorded: 7 left arm + 7 right arm + 3 waist.
// Leg joints are excluded — they are not part of the arm_sdk interface.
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

constexpr int   kNumJoints    = 17;
constexpr float kSampleDt     = 0.02f;  // 50 Hz
constexpr int   kFrameRate    = static_cast<int>(1.0f / kSampleDt);

// Zero-stiffness gains: kp=0 disables position holding, small kd gives just
// enough damping to keep the arm from oscillating while you move it by hand.
constexpr float kDampKp       = 0.f;
constexpr float kDampKd       = 0.8f;
constexpr float kRampDuration = 2.0f;   // seconds for weight ramp in/out

// Writes recorded frames to a .seq YAML file.
// Format mirrors motion.seq: CompositeSeq with one MultiValueSeq component.
bool SaveSeq(const std::string& path,
             const std::vector<std::array<float, kNumJoints>>& frames) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "Cannot open file for writing: " << path << "\n";
        return false;
    }

    YAML::Emitter out(f);
    out.SetDoublePrecision(8);

    out << YAML::BeginMap;
    out << YAML::Key << "type"           << YAML::Value << "CompositeSeq";
    out << YAML::Key << "content"        << YAML::Value << "G1ArmMotion";
    out << YAML::Key << "format_version" << YAML::Value << 4;
    out << YAML::Key << "frame_rate"     << YAML::Value << kFrameRate;
    out << YAML::Key << "num_frames"     << YAML::Value << (int)frames.size();
    out << YAML::Key << "components"     << YAML::Value;
    out << YAML::BeginSeq;

    out << YAML::BeginMap;
    out << YAML::Key << "type"       << YAML::Value << "MultiValueSeq";
    out << YAML::Key << "content"    << YAML::Value << "JointDisplacement";
    out << YAML::Key << "frame_rate" << YAML::Value << kFrameRate;
    out << YAML::Key << "num_frames" << YAML::Value << (int)frames.size();
    out << YAML::Key << "num_parts"  << YAML::Value << kNumJoints;
    out << YAML::Key << "frames"     << YAML::Value;
    out << YAML::BeginSeq;
    for (const auto& frame : frames) {
        out << YAML::Flow << YAML::BeginSeq;
        for (float v : frame) out << v;
        out << YAML::EndSeq;
    }
    out << YAML::EndSeq;  // frames
    out << YAML::EndMap;  // component

    out << YAML::EndSeq;  // components
    out << YAML::EndMap;  // root

    return f.good();
}

int main(int argc, char const* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0]
                  << " <network_interface> <output_file>\n"
                  << "Example: " << argv[0] << " eth0 wave.seq\n";
        return -1;
    }

    const std::string network_interface = argv[1];
    const std::string filepath          = argv[2];

    unitree::robot::ChannelFactory::Instance()->Init(0, network_interface);

    using LowCmd   = unitree_hg::msg::dds_::LowCmd_;
    using LowState = unitree_hg::msg::dds_::LowState_;

    // Publisher: arm_sdk overlay — sport_mode keeps the legs under control
    unitree::robot::ChannelPublisherPtr<LowCmd> pub;
    pub.reset(new unitree::robot::ChannelPublisher<LowCmd>(kTopicArmSDK));
    pub->InitChannel();

    // Subscriber: read joint positions at the robot's publish rate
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

    // Shared state between the main thread and the publisher thread.
    // The publisher must keep streaming at all times to hold arm_sdk authority.
    std::atomic<float> weight{0.f};
    auto period = std::chrono::milliseconds(static_cast<int>(kSampleDt * 1000.f));

    // Helper: read the current 17 arm joint positions from the cached state
    auto read_arm_positions = [&]() {
        std::array<float, kNumJoints> q{};
        std::lock_guard<std::mutex> lk(state_mutex);
        for (int i = 0; i < kNumJoints; ++i) {
            q[i] = state_msg.motor_state().at(kArmJoints[i]).q();
        }
        return q;
    };

    // Continuous publisher: sends zero-stiffness commands so the arms stay
    // backdrivable. q is set to the live measured position so as soon as the
    // user lets go, the small kd damping settles the arm right where it is.
    std::atomic<bool> stop_publisher{false};
    std::thread publisher_thread([&]() {
        LowCmd cmd{};
        while (!stop_publisher.load()) {
            auto q_now = read_arm_positions();
            cmd.motor_cmd().at(JointIndex::kNotUsedJoint).q(weight.load());
            for (int j = 0; j < kNumJoints; ++j) {
                cmd.motor_cmd().at(kArmJoints[j]).q(q_now[j]);
                cmd.motor_cmd().at(kArmJoints[j]).dq(0.f);
                cmd.motor_cmd().at(kArmJoints[j]).kp(kDampKp);
                cmd.motor_cmd().at(kArmJoints[j]).kd(kDampKd);
                cmd.motor_cmd().at(kArmJoints[j]).tau(0.f);
            }
            pub->Write(cmd);
            std::this_thread::sleep_for(period);
        }
    });

    std::signal(SIGINT, SigintHandler);

    std::cout << "\nPress ENTER to engage damping mode (arms become free)...\n";
    std::cin.get();

    // Phase 1: ramp weight 0 → 1 so arm_sdk takes over smoothly from sport_mode
    std::cout << "Engaging damping (" << kRampDuration << " s)...\n";
    int ramp_steps = static_cast<int>(kRampDuration / kSampleDt);
    for (int i = 0; i < ramp_steps; ++i) {
        weight.store(static_cast<float>(i + 1) / ramp_steps);
        std::this_thread::sleep_for(period);
    }
    std::cout << "Arms are now backdrivable — move them by hand.\n";

    std::cout << "\nPress ENTER to START recording...\n";
    std::cin.get();

    // Phase 2: capture frames at kSampleDt cadence
    std::vector<std::array<float, kNumJoints>> frames;
    std::atomic<bool> stop_recording{false};
    std::thread record_thread([&]() {
        while (!stop_recording.load()) {
            frames.push_back(read_arm_positions());
            std::this_thread::sleep_for(period);
        }
    });

    std::cout << "Recording... Press ENTER to STOP.\n";
    std::cin.get();
    stop_recording.store(true);
    record_thread.join();

    float total_sec = static_cast<float>(frames.size()) * kSampleDt;
    std::cout << "Captured " << frames.size() << " frames ("
              << total_sec << " s).\n";

    // Phase 3: ramp weight 1 → 0 so sport_mode resumes full arm authority
    std::cout << "Releasing damping (" << kRampDuration << " s)...\n";
    for (int i = ramp_steps - 1; i >= 0; --i) {
        weight.store(static_cast<float>(i) / ramp_steps);
        std::this_thread::sleep_for(period);
    }
    weight.store(0.f);
    std::this_thread::sleep_for(period);

    stop_publisher.store(true);
    publisher_thread.join();

    std::cout << "Saving to: " << filepath << " ... " << std::flush;
    if (SaveSeq(filepath, frames)) {
        std::cout << "done.\n";
    } else {
        std::cerr << "FAILED.\n";
        return -1;
    }

    return 0;
}
