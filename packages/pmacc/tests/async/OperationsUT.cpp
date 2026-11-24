/*
 * This file is part of PIConGPU.
 * SPDX-License-Identifier: GPL-3.0-or-later OR LGPL-3.0-or-later
 */
#include <pmacc/alpakaHelper/acc.hpp>
#include <pmacc/device/Reduce.hpp>
#include <pmacc/math/Vector.hpp>
#include <pmacc/memory/buffers/DeviceBuffer.hpp>
#include <pmacc/memory/buffers/HostBuffer.hpp>
#include <pmacc/memory/buffers/HostDeviceBuffer.hpp>
#include <pmacc/particles/memory/buffers/ExchangeCounters.hpp>
#include <pmacc/particles/memory/buffers/StackExchangeBuffer.hpp>

#include <alpaka/alpaka.hpp>

#include <memory>
#include <thread>

#include <caravan/alpaka.hpp>
#include <caravan/core.hpp>
#include <catch2/catch_test_macros.hpp>

namespace operations_ut
{
    struct LargeValue
    {
        int values[40];
    };
} // namespace operations_ut

namespace
{
    struct Increment
    {
        template<typename T_Acc, typename T_View>
        ALPAKA_FN_ACC void operator()(T_Acc const&, T_View values) const
        {
            ++values[0];
        }
    };

    struct WriteCounters
    {
        template<typename T_Acc, typename T_Counters>
        ALPAKA_FN_ACC void operator()(T_Acc const&, T_Counters counters) const
        {
            counters[0] = 7u;
            counters[1] = 3u;
        }
    };

    //! write only the index-entry counter, to prove the two lengths stay independent
    struct WriteLopsided
    {
        template<typename T_Acc, typename T_Counters>
        ALPAKA_FN_ACC void operator()(T_Acc const&, T_Counters counters) const
        {
            counters[0] = 0u;
            counters[1] = 11u;
        }
    };
} // namespace

TEST_CASE("PMacc explicitly composes and owns a local accelerator step", "[async][memory]")
{
    auto const deviceManager = pmacc::manager::Device<pmacc::ComputeDevice>::get().current();
    pmacc::ComputeDeviceQueue queue = caravan::alpaka::detail::makeQueue<pmacc::ComputeDeviceQueue>(deviceManager);
    auto const one = pmacc::MemSpace<DIM1>::create(1);
    auto const extent = one.toAlpakaMemVec();
    auto const workExtent = pmacc::DataSpace<DIM1>::create(1).toAlpakaKernelVec();
    auto const threadSpec = ::alpaka::onHost::ThreadSpec{workExtent, workExtent};

    auto input = std::make_unique<pmacc::HostBuffer<int, DIM1>>(one);
    auto device = std::make_unique<pmacc::DeviceBuffer<int, DIM1>>(one);
    pmacc::HostBuffer<int, DIM1> output(one);
    input->data()[0] = 41;

    auto step = caravan::alpaka::fill(queue, device->getOwnedAlpakaView(), 0u)
                | caravan::sequence(
                    caravan::alpaka::copy(queue, device->getOwnedAlpakaView(), input->getOwnedAlpakaView(), extent))
                | caravan::sequence(
                    caravan::alpaka::kernel(
                        queue,
                        threadSpec,
                        Increment{},
                        caravan::retain(device->data(), device->getOwnedAlpakaView())))
                | caravan::sequence(
                    caravan::alpaka::copy(queue, output.getOwnedAlpakaView(), device->getOwnedAlpakaView(), extent));

    caravan::ControlContext context;
    auto const applicationThread = std::this_thread::get_id();
    bool continued = false;
    auto completion = context.spawn(
        context.onControl(std::move(step))
        | caravan::then(
            [&]
            {
                CHECK(std::this_thread::get_id() == applicationThread);
                continued = true;
            }));
    input.reset();
    device.reset();
    context.wait(completion);

    CHECK(output.data()[0] == 42);
    CHECK(continued);
}

TEST_CASE("Exchange counters reset from the host and publish from the device", "[async][memory]")
{
    auto& device = pmacc::Environment<>::get().DeviceContext();
    pmacc::ComputeDeviceQueue queue = caravan::alpaka::detail::makeQueue<pmacc::ComputeDeviceQueue>(
        pmacc::manager::Device<pmacc::ComputeDevice>::get().current());
    auto const workExtent = pmacc::DataSpace<DIM1>::create(1).toAlpakaKernelVec();
    auto const threadSpec = ::alpaka::onHost::ThreadSpec{workExtent, workExtent};
    pmacc::ExchangeCounters<unsigned int, 2u> counters;

    auto const verifyWritten = [&counters]
    {
        CHECK(counters.hostValue(0u) == 7u);
        CHECK(counters.hostValue(1u) == 3u);
    };
    auto const verifyCleared = [&counters]
    {
        CHECK(counters.hostValue(0u) == 0u);
        CHECK(counters.hostValue(1u) == 0u);
    };

    SECTION("Explicit queue")
    {
        caravan::syncWait(
            counters.reset(queue)
            | caravan::alpaka::sequence(
                caravan::alpaka::kernel(queue, threadSpec, WriteCounters{}, counters.deviceData()))
            | caravan::alpaka::sequence(counters.publish(queue)));
        verifyWritten();
        // A second reset must clear both counters, not leave the previous chunk sizes behind.
        caravan::syncWait(counters.reset(queue) | caravan::alpaka::sequence(counters.publish(queue)));
        verifyCleared();
    }
    SECTION("Managed queue")
    {
        caravan::syncWait(
            caravan::alpaka::withDevice(
                device,
                counters.reset()
                    | caravan::alpaka::sequence(
                        caravan::alpaka::kernel(threadSpec, WriteCounters{}, counters.deviceData()))
                    | caravan::alpaka::sequence(counters.publish())));
        verifyWritten();
        caravan::syncWait(
            caravan::alpaka::withDevice(device, counters.reset() | caravan::alpaka::sequence(counters.publish())));
        verifyCleared();
    }
}

TEST_CASE("Send stack stamps published counters onto the transport buffers", "[async][memory]")
{
    auto& device = pmacc::Environment<>::get().DeviceContext();
    auto const workExtent = pmacc::DataSpace<DIM1>::create(1).toAlpakaKernelVec();
    auto const threadSpec = ::alpaka::onHost::ThreadSpec{workExtent, workExtent};
    auto const extent = pmacc::DataSpace<DIM1>::create(16u);

    using IndexEntry = pmacc::ExchangeMemoryIndex<pmacc::vint_t, DIM1>;
    pmacc::Exchange<int, DIM1> frames(extent, 1u, 100u);
    pmacc::Exchange<IndexEntry, DIM1> indices(extent, 1u, 101u);
    pmacc::ExchangeCounterBlock counters;
    pmacc::SendExchangeStack<int, IndexEntry, DIM1> stack(frames, indices, counters);

    // The push box must be buildable from the same counter block the packing kernel writes.
    [[maybe_unused]] auto pushBox = stack.getDeviceExchangePushDataBox();

    SECTION("Explicit queue")
    {
        auto step = stack.reset()
                    | caravan::sequence(caravan::alpaka::kernel(threadSpec, WriteCounters{}, counters.deviceData()))
                    | caravan::sequence(stack.publish());
        caravan::syncWait(caravan::alpaka::withDevice(device, std::move(step)));

        CHECK(stack.payloadCount() == 7u);
        CHECK(stack.indexCount() == 3u);
        // The published counts must reach the buffers the MPI transfers are sized from.
        CHECK(frames.getDeviceBuffer().size() == 7u);
        CHECK(indices.getDeviceBuffer().size() == 3u);

        caravan::syncWait(caravan::alpaka::withDevice(device, stack.reset() | caravan::sequence(stack.publish())));
        CHECK(stack.payloadCount() == 0u);
        CHECK(stack.indexCount() == 0u);
        CHECK(frames.getDeviceBuffer().size() == 0u);
        CHECK(indices.getDeviceBuffer().size() == 0u);
    }
    SECTION("Disjoint payload and index lengths")
    {
        // A chunk can hold many frames but few index entries and vice versa; each buffer must
        // carry its own length instead of sharing one.
        auto step = stack.reset()
                    | caravan::sequence(caravan::alpaka::kernel(threadSpec, WriteLopsided{}, counters.deviceData()))
                    | caravan::sequence(stack.publish());
        caravan::syncWait(caravan::alpaka::withDevice(device, std::move(step)));

        CHECK(frames.getDeviceBuffer().size() == 0u);
        CHECK(indices.getDeviceBuffer().size() == 11u);
    }
}

TEST_CASE("DeviceBuffer value fill is a lazy sender", "[async][memory]")
{
    auto& device = pmacc::Environment<>::get().DeviceContext();
    auto const extent = pmacc::MemSpace<DIM1>{3u};

    pmacc::HostDeviceBuffer<int, DIM1> small(extent);
    auto smallFill = small.getDeviceBuffer().setValue(42);
    static_assert(caravan::Sender<decltype(smallFill)>);
    caravan::syncWait(caravan::alpaka::withDevice(device, std::move(smallFill)));
    caravan::syncWait(caravan::alpaka::withDevice(device, small.deviceToHost()));
    for(size_t i = 0u; i < 3u; ++i)
        CHECK(small.getHostBuffer().data()[i] == 42);

    pmacc::HostDeviceBuffer<operations_ut::LargeValue, DIM1> large(extent);
    operations_ut::LargeValue value{};
    value.values[0] = 17;
    value.values[39] = 23;
    caravan::syncWait(caravan::alpaka::withDevice(device, large.getDeviceBuffer().setValue(value)));
    caravan::syncWait(caravan::alpaka::withDevice(device, large.deviceToHost()));
    for(size_t i = 0u; i < 3u; ++i)
    {
        CHECK(large.getHostBuffer().data()[i].values[0] == 17);
        CHECK(large.getHostBuffer().data()[i].values[39] == 23);
    }
}

TEST_CASE("Device reduction returns a lazy sender", "[async][reduce]")
{
    auto& device = pmacc::Environment<>::get().DeviceContext();
    pmacc::HostDeviceBuffer<int, DIM1> input(pmacc::MemSpace<DIM1>{4u});
    input.getHostBuffer().data()[0] = 1;
    input.getHostBuffer().data()[1] = 2;
    input.getHostBuffer().data()[2] = 3;
    input.getHostBuffer().data()[3] = 4;
    caravan::syncWait(caravan::alpaka::withDevice(device, input.hostToDevice()));

    pmacc::device::Reduce reduce(1024u);
    auto reduction = reduce.reduce(pmacc::math::operation::Add{}, input.getDeviceBuffer().getDataBox(), 4u);
    static_assert(caravan::Sender<decltype(reduction)>);
    auto result = caravan::syncWait<int>(caravan::alpaka::withDevice(device, std::move(reduction)));

    CHECK(result == 10);
}

TEST_CASE("Host-device buffer queue overloads return lazy copies", "[async][memory]")
{
    auto& device = pmacc::Environment<>::get().DeviceContext();
    pmacc::HostDeviceBuffer<int, DIM1> buffer(pmacc::MemSpace<DIM1>{2u});
    buffer.getHostBuffer().data()[0] = 41;
    buffer.getHostBuffer().data()[1] = 99;
    buffer.getHostBuffer().setSizeHostSide(1u);

    caravan::ControlContext context;
    context.wait(context.spawn(caravan::alpaka::withDevice(device, buffer.hostToDevice())));
    CHECK(buffer.getDeviceBuffer().size() == 1u);

    buffer.getHostBuffer().data()[0] = 0;
    buffer.getHostBuffer().data()[1] = 77;
    context.wait(context.spawn(caravan::alpaka::withDevice(device, buffer.deviceToHost())));
    CHECK(buffer.getHostBuffer().size() == 1u);
    CHECK(buffer.getHostBuffer().data()[0] == 41);
    CHECK(buffer.getHostBuffer().data()[1] == 77);
}
