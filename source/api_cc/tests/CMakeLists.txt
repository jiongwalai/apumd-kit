cmake_minimum_required(VERSION 3.9)
project(deepmd_api_test)

file(GLOB TEST_SRC RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" test_*.cc)

# These release fixtures load a model unconditionally. Only register them
# when the corresponding backend is built into the C++ API.
if(ENABLE_PYTORCH AND "${OP_CXX_ABI_PT}" EQUAL "${OP_CXX_ABI}")
  set(TEST_WITH_PYTORCH ON)
else()
  set(TEST_WITH_PYTORCH OFF)
  list(REMOVE_ITEM TEST_SRC
       test_deeppot_pt.cc
       test_deeppot_a_fparam_aparam_pt.cc
       test_deeppot_dpa_pt.cc
       test_deeppot_dpa_pt_spin.cc
       test_deepspin_model_devi.cc
       test_pt_frame_inputs.cc)
endif()
if(NOT ENABLE_TENSORFLOW)
  list(REMOVE_ITEM TEST_SRC
       test_deepdipole.cc
       test_deeppolar.cc
       test_deeppot_a.cc
       test_deeppot_a_fparam_aparam.cc
       test_deeppot_a_fparam_aparam_nframes.cc
       test_deeppot_a_nframes.cc
       test_deeppot_model_devi.cc
       test_deeppot_model_devi_fparam_aparam.cc
       test_deeppot_r.cc
       test_deeppot_tf_spin.cc
       test_dipolecharge.cc
       test_mixed_type.cc)
endif()
if(NOT ENABLE_JAX)
  list(REMOVE_ITEM TEST_SRC test_deeppot_dpa_jax.cc test_deeppot_jax.cc)
endif()
if(NOT ENABLE_PADDLE)
  list(REMOVE_ITEM TEST_SRC test_deeppot_pd.cc)
endif()

add_executable(runUnitTests_cc ${TEST_SRC})
target_link_libraries(runUnitTests_cc GTest::gtest_main ${LIB_DEEPMD_CC}
                      coverage_config)
if(ENABLE_TENSORFLOW)
  target_compile_definitions(runUnitTests_cc PRIVATE BUILD_TENSORFLOW)
  # The session lifecycle tests instantiate TensorFlow graphs directly.
  target_link_libraries(runUnitTests_cc TensorFlow::tensorflow_cc
                        TensorFlow::tensorflow_framework)
endif()
if(ENABLE_JAX)
  target_compile_definitions(runUnitTests_cc PRIVATE BUILD_JAX)
endif()
if(TEST_WITH_PYTORCH)
  target_compile_definitions(runUnitTests_cc PRIVATE BUILD_PYTORCH)
  target_link_libraries(runUnitTests_cc "${TORCH_LIBRARIES}")
endif()

if(UNIX AND NOT APPLE)
  find_library(RT_LIBRARY rt)
  if(RT_LIBRARY)
    target_link_libraries(runUnitTests_cc ${RT_LIBRARY})
  endif()
endif()

target_precompile_headers(runUnitTests_cc PRIVATE test_utils.h)
add_test(
  NAME runUnitTest_cc
  COMMAND runUnitTests_cc
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(runUnitTests_cc PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
target_compile_definitions(runUnitTests_cc PUBLIC ${prec_def})
install(TARGETS runUnitTests_cc DESTINATION bin/)
